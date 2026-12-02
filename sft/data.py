"""Read prepared SFT examples and form schema-homogeneous local batches."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import soundfile as sf
from collators import ChatCollator, VideoCollator
from PIL import Image
from torch.utils.data import Dataset, Sampler
from tts import collect_unified_tts_targets
from voice_collator import VoiceCollator


class TrainingData(Dataset):
    def __init__(self, path):
        self.path = Path(path)
        self.offsets = []
        self.groups = defaultdict(list)
        with self.path.open("rb") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                route = (row["schema"], row["modality"])
                if route[0] not in {"chat", "duplex"} or route[1] not in {"voice", "video"}:
                    raise ValueError(f"Unknown schema or modality at byte {offset}: {route}")
                self.groups[route].append(len(self.offsets))
                self.offsets.append(offset)

    def __len__(self):
        return len(self.offsets)

    def _content(self, parts):
        content = []
        for part in parts:
            if isinstance(part, str):
                content.append(part)
            elif isinstance(part, dict) and set(part) == {"image"}:
                with Image.open(self.path.parent / part["image"]) as image:
                    content.append(image.convert("RGB"))
            elif isinstance(part, dict) and set(part) == {"audio"}:
                audio, rate = sf.read(self.path.parent / part["audio"], dtype="float32")
                if rate != 16000 or audio.ndim != 1 or not audio.size:
                    raise ValueError("Audio segments must be nonempty, mono and sampled at 16 kHz")
                content.append(audio)
            else:
                raise ValueError("Expected text, an image reference, or an audio reference")
        return content

    def __getitem__(self, index):
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[index])
            row = json.loads(stream.readline())
        row["_data_schema"] = row.pop("schema")
        row["_data_type"] = row.pop("modality")
        if row["_data_schema"] == "duplex":
            if not row["turns"]:
                raise ValueError("A duplex example needs at least one turn")
            for turn in row["turns"]:
                turn["user_content"] = self._content(turn["user_content"])
                if turn["action"] not in {"listen", "speak", "delegate"}:
                    raise ValueError("Unknown duplex action")
                if turn["action"] != "listen" and not isinstance(
                    turn.get("assistant_content"), str
                ):
                    raise ValueError("Speak and delegate turns need assistant_content")
        else:
            row["user_content"] = self._content(row["user_content"])
        native_turns = {
            turn["source_turn_index"]
            for turn in row.get("turns", [])
            if row["_data_type"] == "voice"
            and turn.get("text_chunked")
            and turn["action"] == "speak"
            and turn.get("synthetic_event") != "delegate_acknowledgement"
        }
        row["voice_targets"] = []
        row["_tts_targets"] = []
        for target in row.pop("tts_targets", []):
            index, codes = target["turn_index"], target["codes"]
            if type(index) is not int or index < 0 or not isinstance(codes, list) or not codes:
                raise ValueError(
                    "A TTS target needs a turn index and a nonempty list of speech token IDs"
                )
            if any(type(code) is not int or code < 0 for code in codes):
                raise ValueError("Speech token IDs must be nonnegative integers")
            key = "voice_targets" if index in native_turns else "_tts_targets"
            row[key].append(target)
        return row


class MixedBatchSampler(Sampler):
    """Shuffle within each route, then shuffle the resulting batches across ranks."""

    def __init__(self, dataset, batch_size, accumulation, seed, rank, world_size):
        self.groups = [dataset.groups[k] for k in sorted(dataset.groups)]
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.epoch = 1
        window = world_size * accumulation
        count = sum(len(group) // batch_size for group in self.groups)
        self.usable = count // window * window
        if not self.usable:
            raise ValueError("Insufficient examples for one full gradient accumulation window")

    def __len__(self):
        return self.usable // self.world_size

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        batches = []
        for group in self.groups:
            indices = list(group)
            rng.shuffle(indices)
            usable = len(indices) // self.batch_size * self.batch_size
            batches.extend(
                indices[i : i + self.batch_size] for i in range(0, usable, self.batch_size)
            )
        rng.shuffle(batches)
        yield from batches[self.rank : self.usable : self.world_size]


class TrainingCollator:
    def __init__(self, processor, recipe, prompt, dataset, rank):
        common = dict(
            processor=processor,
            max_length=recipe["max_length"],
            max_slice_nums=recipe["max_slice_nums"],
            **recipe["action_weights"],
        )
        self.chat = ChatCollator(**common)
        self.video = VideoCollator(**common, system_prompt=prompt, add_timestamps=False)
        self.voice = VoiceCollator(
            **common, system_prompt=prompt, add_timestamps=False, **recipe["voice_token_weights"]
        )
        self.dataset = dataset
        self.rng = random.Random(recipe["seed"] + 1009 * rank)

    def __call__(self, features):
        schema, modality = features[0]["_data_schema"], features[0]["_data_type"]
        collate = (
            self.chat if schema == "chat" else (self.voice if modality == "voice" else self.video)
        )
        for attempt in range(11):
            batch = collate(features)
            dropped = batch.pop("_dropped_max_length_indices", [])
            if not dropped or attempt == 10:
                break
            for index in dropped:
                replacement = self.rng.choice(self.dataset.groups[(schema, modality)])
                features[index] = self.dataset[replacement]
        batch["voice_targets"], batch["voice_skipped"] = collect_unified_tts_targets(
            features, batch, collate
        )
        for key in ("turn_records", "_batch_sample_count", "_dropped_max_length_count"):
            batch.pop(key, None)
        return modality, batch
