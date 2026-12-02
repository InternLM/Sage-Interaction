from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from collators import (
    AUDIO_PATTERN,
    GENERATED_TIME_LINE_RE,
    IGNORE_INDEX,
    IMAGE_PATTERN,
    VideoCollator,
    parse_timestamp,
    split_content_for_processor,
)
from PIL import Image


def _voice_token_bounds(
    processor: Any, input_str: str, max_length: int | None = None
) -> tuple[Any, Any, Any, Any]:
    """Processor._convert without the built-in <|listen|> removal.

    Returns input_ids, image_bounds, audio_bounds, spk_bounds as torch tensors.
    """
    import torch

    tokenizer = processor.tokenizer
    ids = tokenizer.encode(input_str)
    if max_length is not None:
        ids = ids[:max_length]
    input_ids = torch.tensor(ids, dtype=torch.int32)

    # MiniCPM-o expects one image_bound span per image. Including slice_start/end
    # can mis-pair nested slice markers with outer image markers when many frames
    # are concatenated, producing variable bound lengths such as 64/80/232.
    start_cond = input_ids == tokenizer.im_start_id
    end_cond = input_ids == tokenizer.im_end_id
    image_start_idx = torch.where(start_cond)[0] + 1
    image_end_idx = torch.where(end_cond)[0]
    valid_image_nums = min(len(image_start_idx), len(image_end_idx))
    if valid_image_nums:
        image_bounds = torch.hstack(
            [
                image_start_idx[:valid_image_nums].unsqueeze(-1),
                image_end_idx[:valid_image_nums].unsqueeze(-1),
            ]
        )
    else:
        image_bounds = torch.empty((0, 2), dtype=torch.long)

    audio_start_idx = torch.where(input_ids == tokenizer.audio_start_id)[0]
    audio_end_idx = torch.where(input_ids == tokenizer.audio_end_id)[0]
    if len(audio_start_idx) != len(audio_end_idx):
        raise ValueError("audio start token count does not match audio end token count")
    audio_bounds = (
        torch.hstack([(audio_start_idx + 1).unsqueeze(-1), audio_end_idx.unsqueeze(-1)])
        if len(audio_start_idx)
        else torch.empty((0, 2), dtype=torch.long)
    )

    spk_start_idx = torch.where(input_ids == tokenizer.spk_start_id)[0]
    spk_end_idx = torch.where(input_ids == tokenizer.spk_end_id)[0]
    if len(spk_start_idx) != len(spk_end_idx):
        raise ValueError("speaker start token count does not match speaker end token count")
    spk_bounds = (
        torch.hstack([(spk_start_idx + 1).unsqueeze(-1), spk_end_idx.unsqueeze(-1)])
        if len(spk_start_idx)
        else torch.empty((0, 2), dtype=torch.long)
    )

    return input_ids, image_bounds, audio_bounds, spk_bounds


def _voice_inputs(
    processor: Any,
    images: dict[str, Any] | None,
    audio_phs: list[list[str]] | None,
    texts: Sequence[str],
    *,
    max_slice_nums: int | None = None,
    use_image_id: bool = False,
    max_length: int | None = None,
) -> dict[str, Any]:
    """Build MiniCPM-o model inputs while preserving <|listen|> target tokens."""
    import torch

    split_pattern = f"({re.escape(IMAGE_PATTERN)}|{re.escape(AUDIO_PATTERN)})"
    bs = len(texts)
    if images is not None:
        pixel_values = images["pixel_values"]
        image_sizes = images["image_sizes"]
        tgt_sizes = images["tgt_sizes"]
    else:
        pixel_values, image_sizes, tgt_sizes = [[]] * bs, [[]] * bs, [[]] * bs

    input_ids_list = []
    image_bounds_list = []
    audio_bounds_list = []
    spk_bounds_list = []

    for index, text in enumerate(texts):
        chunks = re.split(split_pattern, text)
        image_tags = re.findall(re.escape(IMAGE_PATTERN), text)
        audio_tags = re.findall(re.escape(AUDIO_PATTERN), text)
        if len(image_tags) != len(image_sizes[index]):
            raise ValueError(f"image placeholders/images mismatch at batch index {index}")
        if audio_phs is not None and len(audio_tags) != len(audio_phs[index]):
            raise ValueError(f"audio placeholders/audios mismatch at batch index {index}")

        image_id = 0
        audio_id = 0
        for chunk_idx, chunk in enumerate(chunks):
            if chunk == IMAGE_PATTERN:
                chunks[chunk_idx] = processor.image_processor.get_slice_image_placeholder(
                    image_sizes[index][image_id],
                    image_id,
                    max_slice_nums,
                    use_image_id,
                )
                image_id += 1
            elif chunk == AUDIO_PATTERN:
                chunks[chunk_idx] = audio_phs[index][audio_id]
                audio_id += 1

        input_ids, image_bounds, audio_bounds, spk_bounds = _voice_token_bounds(
            processor, "".join(chunks), max_length
        )
        if len(image_bounds) != len(image_sizes[index]):
            raise ValueError(
                f"image bound count mismatch at batch index {index}: "
                f"bounds={len(image_bounds)} placeholders={len(image_tags)} images={len(image_sizes[index])}"
            )
        input_ids_list.append(input_ids)
        image_bounds_list.append(image_bounds)
        audio_bounds_list.append(audio_bounds)
        spk_bounds_list.append(spk_bounds)

    padded_input_ids, padding_lengths = processor.pad(input_ids_list, padding_side="left")
    attention_mask = torch.ones_like(padded_input_ids, dtype=torch.bool)
    for i, length in enumerate(padding_lengths):
        if length:
            image_bounds_list[i] = image_bounds_list[i] + length
            audio_bounds_list[i] = audio_bounds_list[i] + length
            spk_bounds_list[i] = spk_bounds_list[i] + length
            attention_mask[i, :length] = False

    return {
        "input_ids": padded_input_ids,
        "attention_mask": attention_mask,
        "pixel_values": pixel_values,
        "image_sizes": image_sizes,
        "image_bound": image_bounds_list,
        "tgt_sizes": tgt_sizes,
        "audio_bounds": audio_bounds_list,
        "spk_bounds": spk_bounds_list,
    }


class VoiceCollator(VideoCollator):
    """Build voice units, mask their input context and weight the action targets."""

    def __init__(
        self, processor, *, delegate_payload_weight, turn_eos_weight, chunk_eos_weight, **kwargs
    ):
        super().__init__(processor, stream_input=True, **kwargs)
        self.delegate_payload_weight = delegate_payload_weight
        self.turn_eos_weight = turn_eos_weight
        self.chunk_eos_weight = chunk_eos_weight
        self.strip_timestamps = True

    def _texts_to_inputs(
        self,
        texts: Sequence[str],
        images_list: Sequence[list[Image.Image]],
        audios_list: Sequence[list[np.ndarray]] | None = None,
        audio_parts: list[list[int]] | None = None,
        *,
        max_length: int | None = None,
        isolate_audio_units: list[bool] | None = None,
    ) -> dict[str, Any]:
        images_list = self._resize_images(images_list)
        if audios_list is None:
            audios_list = [[] for _ in texts]
        image_inputs = self.processor.process_image(
            images=list(images_list),
            do_pad=True,
            max_slice_nums=self.max_slice_nums,
            return_tensors="pt",
        )
        audio_feature_kwargs = {}
        if isolate_audio_units is not None and any(isolate_audio_units):
            from itertools import groupby

            audio_parts = [
                list(range(len(audios))) if isolated else parts
                for audios, parts, isolated in zip(audios_list, audio_parts, isolate_audio_units)
            ]
            merged_lengths = [
                sum(len(audio) for _, audio in group)
                for audios, parts in zip(audios_list, audio_parts)
                for _, group in groupby(zip(parts, audios), key=lambda pair: pair[0])
            ]
            audio_feature_kwargs["max_length"] = min(
                self.processor.audio_processor.n_samples, max([400] + merged_lengths)
            )
        audio_features, audio_feature_lens, audio_phs = self.processor.audio_feature_extract(
            list(audios_list),
            audio_parts,
            self.stream_input,
            self.sampling_rate,
            **audio_feature_kwargs,
        )
        full_inputs = _voice_inputs(
            self.processor,
            image_inputs,
            audio_phs,
            texts,
            max_slice_nums=self.max_slice_nums,
            use_image_id=self.use_image_id,
            max_length=self.max_length if max_length is None else max_length,
        )
        full_inputs["audio_features"] = audio_features
        full_inputs["audio_feature_lens"] = audio_feature_lens
        return full_inputs

    def _speech_unit(self, turn: dict[str, Any]) -> tuple[str, list[Image.Image], list[np.ndarray]]:
        user_text, images, audios, _audio_parts = split_content_for_processor(turn["user_content"])

        # streaming_prefill feeds modalities in image -> audio -> text order.
        user_text = user_text.replace(IMAGE_PATTERN, "").replace(AUDIO_PATTERN, "")
        if self.strip_timestamps:
            user_text = GENERATED_TIME_LINE_RE.sub("", user_text)
        user_text = user_text.strip()
        timestamp_text = ""
        if self.add_timestamps:
            timestamp_seconds = round(parse_timestamp(turn.get("target_time", 0.0)))
            timestamp_text = f"<{timestamp_seconds:.1f} seconds>\n"
        prefill_text = timestamp_text + IMAGE_PATTERN * len(images)
        prefill_text += AUDIO_PATTERN * len(audios)
        if user_text:
            prefill_text += user_text

        text_chunked = bool(turn.get("text_chunked", False))
        raw_assistant_text = str(turn.get("assistant_content") or "")
        # Offline chunks may intentionally start or end with spaces.  Removing
        # them here would make the concatenated training target differ from the
        # original reply.
        assistant_text = raw_assistant_text if text_chunked else raw_assistant_text.strip()
        action = str(turn.get("action") or "")
        if action == "listen":
            target_text = "<|listen|>"
        elif action in {"speak", "delegate"}:
            if not assistant_text.startswith("<|speak|>"):
                assistant_text = "<|speak|>" + assistant_text
            target_text = assistant_text
            if text_chunked:
                chunk_index = int(turn.get("text_chunk_index", -1))
                chunk_count = int(turn.get("text_chunk_count", 0))
                if chunk_count <= 0 or not 0 <= chunk_index < chunk_count:
                    raise ValueError(f"invalid text chunk index/count in turn {turn.get('id')!r}")
                expected_final = chunk_index == chunk_count - 1
                if bool(turn.get("text_chunk_is_final")) != expected_final:
                    raise ValueError(f"text chunk final marker mismatch in turn {turn.get('id')!r}")
                if not target_text.endswith("<|chunk_eos|>"):
                    raise ValueError(
                        f"offline text chunk lacks chunk_eos in turn {turn.get('id')!r}"
                    )
                has_final_suffix = target_text.endswith("<|turn_eos|><|chunk_eos|>")
                if has_final_suffix != expected_final:
                    raise ValueError(
                        f"turn_eos placement does not match final text chunk in "
                        f"turn {turn.get('id')!r}"
                    )
            elif not target_text.endswith("<|chunk_eos|>"):
                if not target_text.endswith("<|turn_eos|>"):
                    target_text += "<|turn_eos|>"
                target_text += "<|chunk_eos|>"
        else:
            raise ValueError(f"Unsupported duplex action {action!r} in turn {turn.get('id')!r}")

        return f"<unit>{prefill_text}{target_text}</unit>", images, audios

    def _duplex_unit_text(self, turn: dict[str, Any]):
        if str(turn.get("action") or "") != "delegate":
            return self._speech_unit(turn)

        user_text, images, audios, _ = split_content_for_processor(turn["user_content"])
        user_text = user_text.replace(IMAGE_PATTERN, "").replace(AUDIO_PATTERN, "")
        if self.strip_timestamps:
            user_text = GENERATED_TIME_LINE_RE.sub("", user_text)
        user_text = user_text.strip()
        timestamp_text = ""
        if self.add_timestamps:
            timestamp_seconds = round(parse_timestamp(turn.get("target_time", 0.0)))
            timestamp_text = f"<{timestamp_seconds:.1f} seconds>\n"
        prefill_text = timestamp_text + IMAGE_PATTERN * len(images) + AUDIO_PATTERN * len(audios)
        if user_text:
            prefill_text += user_text
        target_text = str(turn.get("assistant_content") or "").strip()
        if not target_text.startswith("<|delegate|>"):
            target_text = "<|delegate|>" + target_text
        if not target_text.endswith("<|chunk_eos|>"):
            target_text += "<|chunk_eos|>"
        return f"<unit>{prefill_text}{target_text}</unit>", images, audios

    def _duplex_texts_and_media(self, features: Sequence[dict[str, Any]]):
        texts: list[str] = []
        images_list: list[list[Any]] = []
        audios_list: list[list[np.ndarray]] = []
        audio_parts_list: list[list[int]] = []
        for feature in features:
            unit_texts: list[str] = []
            sample_images: list[Any] = []
            sample_audios: list[np.ndarray] = []
            for turn in feature["turns"]:
                context_event = str(turn.get("context_event") or "")
                tool_content = turn.get("tool_content_before")
                if context_event and tool_content is not None:
                    raise ValueError(
                        f"turn {turn.get('id')!r} has both context_event and tool_content_before"
                    )
                if context_event:
                    unit_texts.append(context_event)
                elif tool_content is not None:
                    unit_texts.append(f"<|im_start|>tool\n{tool_content}<|im_end|>\n")
                unit_text, unit_images, unit_audios = self._duplex_unit_text(turn)
                unit_texts.append(unit_text)
                sample_images.extend(unit_images)
                sample_audios.extend(unit_audios)
            system_prefix = self._duplex_system_prefix(
                feature.get("system"),
                feature.get("system_append"),
            )
            texts.append(system_prefix + "".join(unit_texts))
            images_list.append(sample_images)
            audios_list.append(sample_audios)
            audio_parts_list.append([0] * len(sample_audios))
        return texts, images_list, audios_list, audio_parts_list

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, Any]:
        full_texts, full_images, full_audios, audio_parts = self._duplex_texts_and_media(features)
        full_inputs = self._texts_to_inputs(
            full_texts,
            full_images,
            full_audios,
            audio_parts,
            isolate_audio_units=[
                bool(feature.get("isolate_audio_units", False)) for feature in features
            ],
        )
        input_ids = full_inputs["input_ids"]
        labels = torch.full_like(input_ids, IGNORE_INDEX, dtype=torch.int64)
        loss_weights = torch.ones_like(input_ids, dtype=torch.float32)
        delegate_payload_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        turn_records: list[dict[str, Any]] = []
        unpadded_lens = [int(x) for x in full_inputs["attention_mask"].sum(dim=1).tolist()]
        seq_len = int(input_ids.shape[1])

        for row_idx, feature in enumerate(features):
            unpadded_len = unpadded_lens[row_idx]
            pad = seq_len - unpadded_len
            ids = [int(x) for x in input_ids[row_idx, pad : pad + unpadded_len].tolist()]
            search_pos = 0

            for local_turn_idx, turn in enumerate(feature["turns"]):
                unit_start = self._find_token(ids, self.unit_id, search_pos, len(ids))
                if unit_start < 0:
                    break
                unit_end = self._find_token(ids, self.unit_end_id, unit_start + 1, len(ids))
                scan_end = unit_end if unit_end >= 0 else len(ids)
                action = str(turn.get("action") or "")
                expected_id = {
                    "listen": self.listen_id,
                    "speak": self.speak_id,
                    "delegate": self.delegate_id,
                }.get(action)
                if expected_id is None:
                    raise ValueError(f"unsupported async delegate action: {action!r}")
                action_input_pos = self._find_token(ids, expected_id, unit_start + 1, scan_end)
                if action_input_pos < 0:
                    break
                if action_input_pos == 0:
                    raise ValueError("duplex action cannot be the first token")

                target_complete = True
                if action == "listen":
                    target_input_end = action_input_pos + 1
                elif action == "delegate":
                    chunk_eos_pos = self._find_token(
                        ids, self.chunk_eos_id, action_input_pos + 1, scan_end
                    )
                    if chunk_eos_pos < 0:
                        target_input_end = scan_end
                        target_complete = False
                    else:
                        target_input_end = chunk_eos_pos + 1
                else:
                    turn_eos_pos = self._find_token(
                        ids, self.turn_eos_id, action_input_pos + 1, scan_end
                    )
                    chunk_eos_pos = self._find_token(
                        ids, self.chunk_eos_id, action_input_pos + 1, scan_end
                    )
                    if turn_eos_pos < 0 or chunk_eos_pos != turn_eos_pos + 1:
                        target_input_end = scan_end
                        target_complete = False
                    else:
                        target_input_end = chunk_eos_pos + 1

                label_start = action_input_pos - 1
                label_end = target_input_end - 1
                labels[row_idx, pad + label_start : pad + label_end] = input_ids[
                    row_idx, pad + action_input_pos : pad + target_input_end
                ].long()
                action_label_pos = pad + label_start
                if action == "listen":
                    loss_weights[row_idx, action_label_pos] = self.listen_weight
                elif action == "speak":
                    loss_weights[row_idx, action_label_pos] = self.speak_weight
                else:
                    loss_weights[row_idx, action_label_pos] = self.delegate_weight
                    # Weight every token after the delegate action through the
                    # JSON payload terminator.  This strengthens the binding
                    # <|delegate|> -> {"query": ...} without changing the wire
                    # format or adding another special token.
                    loss_weights[row_idx, action_label_pos + 1 : pad + label_end] = (
                        self.delegate_payload_weight
                    )
                    # Focal payload weighting covers JSON content only. The
                    # action and chunk terminator retain their own objectives.
                    payload_label_end = pad + label_end - int(target_complete)
                    delegate_payload_mask[row_idx, action_label_pos + 1 : payload_label_end] = True

                turn_records.append(
                    {
                        "row_idx": row_idx,
                        "label_pos": action_label_pos,
                        "turn_index": local_turn_idx,
                        "local_turn_index": local_turn_idx,
                        "original_turn_index": turn.get("source_turn_index", local_turn_idx),
                        "gold_action": action,
                        "audio_chunk_index": turn.get("audio_chunk_index"),
                        "truncated": not target_complete,
                    }
                )
                search_pos = unit_end + 1 if unit_end >= 0 else len(ids)

        full_inputs["labels"] = labels
        full_inputs["delegate_payload_mask"] = delegate_payload_mask
        full_inputs["position_ids"] = (
            torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand_as(input_ids).clone()
        )
        full_inputs["turn_records"] = turn_records
        if self.return_loss_weights:
            full_inputs["loss_weights"] = loss_weights
        for record in turn_records:
            turn = features[record["row_idx"]]["turns"][record["local_turn_index"]]
            if (
                record["gold_action"] == "speak"
                and self.speak_boundary_weight > 0
                and isinstance(turn.get("audio_chunk_index"), int)
                and turn["audio_chunk_index"] >= 0
            ):
                loss_weights[record["row_idx"], record["label_pos"]] = self.speak_boundary_weight
        for token_id, weight in (
            (self.turn_eos_id, self.turn_eos_weight),
            (self.chunk_eos_id, self.chunk_eos_weight),
        ):
            selected = labels.eq(token_id)
            loss_weights[selected] = loss_weights[selected].clamp_min(weight)
        return full_inputs
