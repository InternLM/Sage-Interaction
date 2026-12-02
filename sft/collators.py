from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image

IMAGE_PATTERN = "<image>./</image>"
AUDIO_PATTERN = "<audio>./</audio>"
TTS_BOS_TOKEN = "<|tts_bos|>"
TTS_EOS_TOKEN = "<|tts_eos|>"
IGNORE_INDEX = -100
GENERATED_TIME_LINE_RE = re.compile(r"<\s*[0-9]+(?:\.[0-9]+)?\s*seconds\s*>")


def resize_image_to_max_pixels(image: Image.Image, max_pixels: int) -> Image.Image:
    if max_pixels <= 0:
        return image
    width, height = image.size
    pixels = width * height
    if pixels <= max_pixels or width <= 0 or height <= 0:
        return image
    scale = math.sqrt(max_pixels / float(pixels))
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))
    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)


def resize_image_to_fixed_square(image: Image.Image, size: int) -> Image.Image:
    if size <= 0:
        return image
    if image.size == (size, size):
        return image
    width, height = image.size
    if width <= 0 or height <= 0:
        return image.resize((size, size), Image.Resampling.LANCZOS)
    scale = min(size / float(width), size / float(height))
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    resized = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    left = (size - new_width) // 2
    top = (size - new_height) // 2
    canvas.paste(resized, (left, top))
    return canvas


def concat_high_fps_frames(
    images: Sequence[Image.Image],
    *,
    background_color: tuple[int, int, int] = (255, 255, 255),
    separator_color: tuple[int, int, int] = (0, 0, 0),
    separator_width: int = 6,
) -> Image.Image:
    """Pack frames into a strip whose direction follows their orientation."""
    if not images:
        raise ValueError("Cannot concatenate an empty frame list")
    if len(images) == 1:
        return images[0].convert("RGB")

    cell_width = max(image.width for image in images)
    cell_height = max(image.height for image in images)
    average_aspect_ratio = sum(image.width / max(1, image.height) for image in images) / len(images)
    if average_aspect_ratio >= 1.0:
        rows, columns = 1, len(images)
    else:
        rows, columns = len(images), 1

    canvas_width = columns * cell_width + (columns - 1) * separator_width
    canvas_height = rows * cell_height + (rows - 1) * separator_width
    canvas = Image.new("RGB", (canvas_width, canvas_height), separator_color)

    for index, image in enumerate(images):
        rgb_image = image.convert("RGB")
        scale = min(cell_width / rgb_image.width, cell_height / rgb_image.height)
        resized_width = max(1, round(rgb_image.width * scale))
        resized_height = max(1, round(rgb_image.height * scale))
        resized = rgb_image.resize((resized_width, resized_height), Image.Resampling.BICUBIC)
        cell = Image.new("RGB", (cell_width, cell_height), background_color)
        cell.paste(
            resized,
            ((cell_width - resized_width) // 2, (cell_height - resized_height) // 2),
        )
        row, column = divmod(index, columns)
        x = column * (cell_width + separator_width)
        y = row * (cell_height + separator_width)
        canvas.paste(cell, (x, y))

    return canvas


def parse_timestamp(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def split_content_for_processor(
    content: Sequence[Any],
) -> tuple[str, list[Image.Image], list[np.ndarray], list[int]]:
    images: list[Image.Image] = []
    audios: list[np.ndarray] = []
    audio_parts: list[int] = []
    text_parts: list[str] = []
    for idx, item in enumerate(content):
        if isinstance(item, Image.Image):
            images.append(item)
            text_parts.append(IMAGE_PATTERN)
        elif isinstance(item, np.ndarray):
            audios.append(item)
            audio_parts.append(idx)
            text_parts.append(AUDIO_PATTERN)
        elif isinstance(item, str):
            text_parts.append(item)
        else:
            raise TypeError(f"Unsupported content item: {type(item)!r}")
    return "".join(text_parts), images, audios, audio_parts


def _convert_keep_tokens(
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

    # Each source image and each HD slice has its own vision embedding and token
    # span. Keep both kinds of bounds so scatter_ receives matching lengths.
    start_cond = (input_ids == tokenizer.im_start_id) | (input_ids == tokenizer.slice_start_id)
    end_cond = (input_ids == tokenizer.im_end_id) | (input_ids == tokenizer.slice_end_id)
    image_start_idx = torch.where(start_cond)[0] + 1
    image_end_idx = torch.where(end_cond)[0]
    if len(image_start_idx) != len(image_end_idx):
        raise ValueError("image/slice start token count does not match end token count")
    if len(image_start_idx):
        image_bounds = torch.hstack([image_start_idx.unsqueeze(-1), image_end_idx.unsqueeze(-1)])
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


def convert_omni_to_inputs_keep_listen(
    processor: Any,
    images: dict[str, Any] | None,
    audio_phs: list[list[str]] | None,
    texts: Sequence[str],
    *,
    max_slice_nums: Any = None,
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
                image_max_slice_nums = (
                    max_slice_nums[index][image_id]
                    if isinstance(max_slice_nums, (list, tuple))
                    else max_slice_nums
                )
                chunks[chunk_idx] = processor.image_processor.get_slice_image_placeholder(
                    image_sizes[index][image_id],
                    image_id,
                    image_max_slice_nums,
                    use_image_id,
                )
                image_id += 1
            elif chunk == AUDIO_PATTERN:
                chunks[chunk_idx] = audio_phs[index][audio_id]
                audio_id += 1

        input_ids, image_bounds, audio_bounds, spk_bounds = _convert_keep_tokens(
            processor, "".join(chunks), max_length
        )
        if len(image_bounds) != len(pixel_values[index]):
            raise ValueError(
                f"image bound count mismatch at batch index {index}: "
                f"bounds={len(image_bounds)} vision_inputs={len(pixel_values[index])} "
                f"placeholders={len(image_tags)} images={len(image_sizes[index])}"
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


class ChatCollator:
    """Collate interaction samples into MiniCPM-o SFT tensors.

    The returned batch matches MiniCPM-o forward(data=...) plus `labels`. When
    `return_loss_weights=True`, the batch also includes token-level
    `loss_weights` for a trainer that supports weighted CE.
    """

    def __init__(
        self,
        processor: Any,
        *,
        max_length: int | None = 4096,
        max_slice_nums: int = 1,
        use_image_id: bool = False,
        stream_input: bool = False,
        use_tts_template: bool = True,
        sampling_rate: int = 16000,
        listen_weight: float = 0.4,
        speak_weight: float = 2.0,
        speak_boundary_weight: float = 0.0,
        delegate_weight: float = 2.0,
        max_image_pixels: int = 0,
        force_image_size: int = 0,
        return_loss_weights: bool = True,
    ) -> None:
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.max_length = max_length
        self.max_slice_nums = max_slice_nums
        self.use_image_id = use_image_id
        self.stream_input = stream_input
        self.use_tts_template = bool(use_tts_template)
        self.sampling_rate = sampling_rate
        self.listen_weight = listen_weight
        self.speak_weight = speak_weight
        self.speak_boundary_weight = speak_boundary_weight
        self.delegate_weight = delegate_weight
        self.max_image_pixels = max_image_pixels
        self.force_image_size = force_image_size
        self.return_loss_weights = return_loss_weights

    def _resize_images(self, images_list: Sequence[list[Image.Image]]) -> list[list[Image.Image]]:
        if self.force_image_size > 0:
            return [
                [resize_image_to_fixed_square(image, self.force_image_size) for image in images]
                for images in images_list
            ]
        if self.max_image_pixels <= 0:
            return [list(images) for images in images_list]
        return [
            [resize_image_to_max_pixels(image, self.max_image_pixels) for image in images]
            for images in images_list
        ]

    def _texts_and_media(
        self, features: Sequence[dict[str, Any]]
    ) -> tuple[
        list[str],
        list[str],
        list[list[Image.Image]],
        list[list[np.ndarray]],
        list[list[int]] | None,
    ]:
        prompt_texts = []
        full_texts = []
        images_list = []
        audios_list = []
        audio_parts_list = []

        for feature in features:
            user_text, images, audios, audio_parts = split_content_for_processor(
                feature["user_content"]
            )
            system_msgs = (
                [{"role": "system", "content": str(feature["system"])}]
                if feature.get("system") is not None
                else []
            )
            prompt_msg = system_msgs + [{"role": "user", "content": user_text}]
            assistant_content = str(feature["assistant_content"])
            if self.use_tts_template:
                assistant_content = assistant_content.removeprefix(TTS_BOS_TOKEN)
                assistant_content = assistant_content.removesuffix(TTS_EOS_TOKEN)
                assistant_content = TTS_BOS_TOKEN + assistant_content + TTS_EOS_TOKEN
            full_msgs = system_msgs + [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": assistant_content},
            ]
            prompt_text = self.tokenizer.apply_chat_template(
                prompt_msg,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
                use_tts_template=self.use_tts_template,
            )
            full_text = self.tokenizer.apply_chat_template(
                full_msgs,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
                use_tts_template=self.use_tts_template,
            )
            prompt_texts.append(prompt_text)
            full_texts.append(full_text)
            images_list.append(images)
            audios_list.append(audios)
            # model.chat groups every audio segment in one message under the
            # same part id.  Preserve the same grouping for interleaved inputs.
            audio_parts_list.append([0] * len(audios) if audios else audio_parts)

        if not any(audio_parts_list):
            audio_parts = None
        else:
            audio_parts = audio_parts_list
        return prompt_texts, full_texts, images_list, audios_list, audio_parts

    def _texts_to_inputs(
        self,
        texts: Sequence[str],
        images_list: Sequence[list[Image.Image]],
        *,
        max_length: int | None = None,
        image_max_slice_nums: Sequence[Sequence[int]] | None = None,
        audios_list: Sequence[list[np.ndarray]] | None = None,
        audio_parts: Sequence[list[int]] | None = None,
    ) -> dict[str, Any]:
        texts = list(texts)
        images_list = self._resize_images(images_list)
        image_inputs = self._process_images(images_list, image_max_slice_nums)
        if audios_list is None:
            audios_list = [[] for _ in texts]
        audio_placeholders = [
            [
                self.processor.get_audio_placeholder(len(audio), chunk_input=self.stream_input)
                for audio in audios
            ]
            for audios in audios_list
        ]
        effective_max_length = self.max_length if max_length is None else max_length
        raw_lengths = [
            self._text_to_input_length(
                text,
                image_inputs["image_sizes"][idx],
                audio_placeholders=audio_placeholders[idx],
                image_max_slice_nums=(
                    image_max_slice_nums[idx] if image_max_slice_nums is not None else None
                ),
            )
            for idx, text in enumerate(texts)
        ]
        dropped_mask = [
            effective_max_length is not None and length > int(effective_max_length)
            for length in raw_lengths
        ]
        if any(dropped_mask):
            # Keep distributed/FSDP batch calls aligned while making overlength
            # rows contribute exactly zero loss. Replace their model input with
            # a tiny media-free placeholder; collators mask all labels below.
            dummy_text = self.tokenizer.eos_token or self.tokenizer.bos_token or " "
            texts = [dummy_text if dropped else text for text, dropped in zip(texts, dropped_mask)]
            images_list = [
                [] if dropped else images for images, dropped in zip(images_list, dropped_mask)
            ]
            if image_max_slice_nums is not None:
                image_max_slice_nums = [
                    [] if dropped else list(slice_nums)
                    for slice_nums, dropped in zip(image_max_slice_nums, dropped_mask)
                ]
            image_inputs = self._process_images(images_list, image_max_slice_nums)
            audios_list = [
                [] if dropped else audios for audios, dropped in zip(audios_list, dropped_mask)
            ]
            if audio_parts is not None:
                audio_parts = [
                    [] if dropped else parts for parts, dropped in zip(audio_parts, dropped_mask)
                ]
        audio_features, audio_feature_lens, audio_phs = self.processor.audio_feature_extract(
            list(audios_list),
            audio_parts,
            self.stream_input,
            self.sampling_rate,
        )
        full_inputs = convert_omni_to_inputs_keep_listen(
            self.processor,
            image_inputs,
            audio_phs,
            texts,
            max_slice_nums=(
                image_max_slice_nums if image_max_slice_nums is not None else self.max_slice_nums
            ),
            use_image_id=self.use_image_id,
            max_length=effective_max_length,
        )
        full_inputs["audio_features"] = audio_features
        full_inputs["audio_feature_lens"] = audio_feature_lens
        full_inputs["_max_length_dropped_mask"] = dropped_mask
        full_inputs["_raw_input_lengths"] = raw_lengths
        return full_inputs

    def _process_images(
        self,
        images_list: Sequence[list[Image.Image]],
        image_max_slice_nums: Sequence[Sequence[int]] | None,
    ) -> dict[str, Any]:
        if image_max_slice_nums is None:
            return self.processor.process_image(
                images=list(images_list),
                do_pad=True,
                max_slice_nums=self.max_slice_nums,
                return_tensors="pt",
            )

        import torch

        if len(images_list) != len(image_max_slice_nums):
            raise ValueError(
                "image batch and per-image max_slice_nums batch must have the same length"
            )

        pixel_values: list[Any] = []
        image_sizes: list[Any] = []
        tgt_sizes: list[Any] = []
        for sample_images, sample_slice_nums in zip(images_list, image_max_slice_nums):
            if len(sample_images) != len(sample_slice_nums):
                raise ValueError("images and per-image max_slice_nums must have the same length")
            sample_pixel_values: list[Any] = []
            sample_image_sizes: list[Any] = []
            sample_tgt_sizes: list[Any] = []
            for image, max_slices in zip(sample_images, sample_slice_nums):
                processed = self.processor.process_image(
                    images=[image],
                    do_pad=True,
                    max_slice_nums=int(max_slices),
                    return_tensors="pt",
                )
                sample_pixel_values.extend(processed["pixel_values"][0])
                sample_image_sizes.extend(processed["image_sizes"][0])
                current_tgt_sizes = processed["tgt_sizes"][0]
                if torch.is_tensor(current_tgt_sizes):
                    sample_tgt_sizes.append(current_tgt_sizes)
                elif len(current_tgt_sizes):
                    sample_tgt_sizes.append(torch.as_tensor(current_tgt_sizes))
            pixel_values.append(sample_pixel_values)
            image_sizes.append(sample_image_sizes)
            tgt_sizes.append(
                torch.cat(sample_tgt_sizes, dim=0)
                if sample_tgt_sizes
                else torch.empty((0, 2), dtype=torch.int32)
            )
        return {
            "pixel_values": pixel_values,
            "image_sizes": image_sizes,
            "tgt_sizes": tgt_sizes,
        }

    def _text_to_input_length(
        self,
        text: str,
        image_sizes: Sequence[Any],
        *,
        max_length: int | None = None,
        image_max_slice_nums: Sequence[int] | None = None,
        audio_placeholders: Sequence[str] | None = None,
    ) -> int:
        split_pattern = f"({re.escape(IMAGE_PATTERN)}|{re.escape(AUDIO_PATTERN)})"
        chunks = re.split(split_pattern, text)
        image_id = 0
        audio_id = 0
        for chunk_idx, chunk in enumerate(chunks):
            if chunk == IMAGE_PATTERN:
                max_slices = (
                    image_max_slice_nums[image_id]
                    if image_max_slice_nums is not None
                    else self.max_slice_nums
                )
                chunks[chunk_idx] = self.processor.image_processor.get_slice_image_placeholder(
                    image_sizes[image_id],
                    image_id,
                    max_slices,
                    self.use_image_id,
                )
                image_id += 1
            elif chunk == AUDIO_PATTERN:
                if audio_placeholders is None or audio_id >= len(audio_placeholders):
                    raise ValueError(
                        "audio placeholder metadata is required for audio length calculation"
                    )
                else:
                    chunks[chunk_idx] = audio_placeholders[audio_id]
                    audio_id += 1
        ids = self.tokenizer.encode("".join(chunks))
        if max_length is not None:
            ids = ids[:max_length]
        return len(ids)

    def mark_delegate_payload(
        self, labels, payload_mask, row_idx: int, start: int, end: int
    ) -> None:
        """Mark JSON content in a supervised, pre-shifted delegate span."""
        targets = labels[row_idx, start:end].tolist()
        delegate_id = self.tokenizer.convert_tokens_to_ids("<|delegate|>")
        # Stop at the first control token or ignored label, including when the
        # content is truncated. TTS prefixes may precede the action in chat.
        stop_ids = set(self.tokenizer.all_special_ids) | {IGNORE_INDEX}
        for offset, token_id in enumerate(targets):
            if token_id == delegate_id:
                content_start = offset + 1
                content_end = next(
                    (pos for pos in range(content_start, len(targets)) if targets[pos] in stop_ids),
                    len(targets),
                )
                payload_mask[row_idx, start + content_start : start + content_end] = True
                break

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, Any]:
        import torch

        prompt_texts, full_texts, images_list, audios_list, audio_parts = self._texts_and_media(
            features
        )
        images_list = self._resize_images(images_list)

        image_inputs = self.processor.process_image(
            images=images_list,
            do_pad=True,
            max_slice_nums=self.max_slice_nums,
            return_tensors="pt",
        )
        audio_features, audio_feature_lens, audio_phs = self.processor.audio_feature_extract(
            audios_list,
            audio_parts,
            self.stream_input,
            self.sampling_rate,
        )

        full_inputs = convert_omni_to_inputs_keep_listen(
            self.processor,
            image_inputs,
            audio_phs,
            full_texts,
            max_slice_nums=self.max_slice_nums,
            use_image_id=self.use_image_id,
            max_length=self.max_length,
        )
        prompt_inputs = convert_omni_to_inputs_keep_listen(
            self.processor,
            image_inputs,
            audio_phs,
            prompt_texts,
            max_slice_nums=self.max_slice_nums,
            use_image_id=self.use_image_id,
            max_length=self.max_length,
        )

        full_inputs["audio_features"] = audio_features
        full_inputs["audio_feature_lens"] = audio_feature_lens

        input_ids = full_inputs["input_ids"]
        labels = torch.full_like(input_ids, IGNORE_INDEX, dtype=torch.int64)
        delegate_payload_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        loss_weights = torch.ones_like(input_ids, dtype=torch.float32)
        turn_records: list[dict[str, Any]] = []

        full_unpadded_lens = full_inputs["attention_mask"].sum(dim=1).tolist()
        prompt_unpadded_lens = prompt_inputs["attention_mask"].sum(dim=1).tolist()
        seq_len = input_ids.shape[1]

        listen_id = self.tokenizer.convert_tokens_to_ids("<|listen|>")
        speak_id = self.tokenizer.convert_tokens_to_ids("<|speak|>")
        delegate_id = self.tokenizer.convert_tokens_to_ids("<|delegate|>")

        for row_idx, (full_len, prompt_len) in enumerate(
            zip(full_unpadded_lens, prompt_unpadded_lens)
        ):
            pad = seq_len - int(full_len)
            prompt_len = int(prompt_len)
            # With the TTS template, <|tts_bos|> is supplied by model.chat at
            # inference time.  Include it in the supervised assistant span as a
            # boundary target as requested, while keeping the exact same token in
            # the full input prefix.  <|tts_eos|> is part of assistant_content and
            # is therefore supervised naturally at the other boundary.
            supervised_prefix_tokens = 2 if self.use_tts_template else 1
            start = pad + max(prompt_len - supervised_prefix_tokens, 0)
            end = pad + int(full_len) - 1
            if start < end:
                labels[row_idx, start:end] = input_ids[row_idx, start + 1 : end + 1].long()
                action = str(features[row_idx].get("action") or "")
                if action == "delegate":
                    self.mark_delegate_payload(labels, delegate_payload_mask, row_idx, start, end)
                turn_records.append(
                    {
                        "row_idx": row_idx,
                        "label_pos": start,
                        "turn_index": 0,
                        "gold_action": action,
                        "truncated": end >= pad + int(full_len) - 1,
                    }
                )

            for pos in range(start, end):
                target_id = int(labels[row_idx, pos].item())
                if target_id == listen_id:
                    loss_weights[row_idx, pos] = self.listen_weight
                elif target_id == speak_id:
                    loss_weights[row_idx, pos] = self.speak_weight
                elif target_id == delegate_id:
                    loss_weights[row_idx, pos] = self.delegate_weight

        full_inputs["labels"] = labels
        full_inputs["delegate_payload_mask"] = delegate_payload_mask
        full_inputs["position_ids"] = (
            torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand_as(input_ids).clone()
        )
        full_inputs["turn_records"] = turn_records
        if self.return_loss_weights:
            full_inputs["loss_weights"] = loss_weights

        return full_inputs


class VideoCollator(ChatCollator):
    """Collate trajectories using MiniCPMO's full-duplex streaming token schema.

    Unlike :class:`MiniCPMODataCollator`, this collator does not render a
    sequence of ChatML user/assistant messages.  Each trajectory turn becomes a
    duplex unit whose context is supplied by the streaming prefill side and
    whose action/text is generated by the model::

        <|im_start|>system\nStreaming Omni Conversation.<|im_end|>
        <unit><1.0 seconds><image>...</image>optional text<|listen|></unit>
        <unit><2.0 seconds><image>...</image><|speak|>response<|turn_eos|><|chunk_eos|></unit>
        <unit><3.0 seconds>question<|delegate|>{"query":"..."}<|chunk_eos|></unit>
        <|im_start|>tool\n{"type":"delegate_result",...}<|im_end|>

    Labels follow this training script's existing *pre-shifted* convention:
    the logit immediately before an action predicts ``<|listen|>``,
    ``<|speak|>``, or ``<|delegate|>``. Speak/delegate payload text through the
    chunk terminator is supervised; tool results are input context only.
    Wrapper/prefill tokens, including ``<unit>`` and ``</unit>``, are ignored.
    """

    def __init__(
        self,
        processor: Any,
        *,
        system_prompt: str = "Streaming Omni Conversation.",
        add_timestamps: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(processor, **kwargs)
        self.system_prompt = str(system_prompt)
        self.add_timestamps = bool(add_timestamps)

        self.unit_id = self._required_single_token("<unit>")
        self.unit_end_id = self._required_single_token("</unit>")
        self.listen_id = self._required_single_token("<|listen|>")
        self.speak_id = self._required_single_token("<|speak|>")
        self.turn_eos_id = self._required_single_token("<|turn_eos|>")
        self.chunk_eos_id = self._required_single_token("<|chunk_eos|>")
        self.delegate_id = self._required_single_token("<|delegate|>")

    def _required_single_token(self, token: str) -> int:
        token_id = self.tokenizer.convert_tokens_to_ids(token)
        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        if token_id is None or token_id == unk_id:
            raise ValueError(f"Duplex special token is missing from tokenizer: {token}")
        encoded = [int(x) for x in self.tokenizer.encode(token, add_special_tokens=False)]
        if encoded != [int(token_id)]:
            raise ValueError(f"Duplex marker must encode as one token: {token} -> {encoded}")
        return int(token_id)

    def _duplex_system_prefix(
        self,
        system_prompt: str | None = None,
        system_append: str | None = None,
    ) -> str:
        # This is the exact text layout used by MiniCPMODuplex.prepare().
        if system_prompt is not None and system_append is not None:
            raise ValueError("system and system_append are mutually exclusive")
        if system_append is not None and not isinstance(system_append, str):
            raise ValueError("system_append must be a string or null")
        prompt = self.system_prompt if system_prompt is None else str(system_prompt)
        if system_append:
            prompt = f"{prompt}\n\n{system_append}" if prompt else system_append
        return f"<|im_start|>system\n{prompt}<|im_end|>"

    def _duplex_unit_text(
        self, turn: dict[str, Any]
    ) -> tuple[str, list[Image.Image], list[int], list[np.ndarray], list[int]]:
        user_text, images, audios, _audio_parts = split_content_for_processor(turn["user_content"])

        image_max_slice_nums = [self.max_slice_nums] * len(images)
        # Packing multiple high-FPS frames into one composite image destroys
        # frame/audio alternation.  Keep individual images whenever audio is
        # present; retain the old packing optimization for visual-only units.
        if len(images) > 1 and not audios:
            packed_frame_count = len(images) - 1
            images = [images[0], concat_high_fps_frames(images[1:])]
            image_max_slice_nums = [
                self.max_slice_nums,
                packed_frame_count * self.max_slice_nums,
            ]

        # Retain media order from user_content.  This makes audio-enabled units
        # [image_1, audio_1, image_2, audio_2, ...].
        media_pattern = "".join(
            re.findall(
                f"{re.escape(IMAGE_PATTERN)}|{re.escape(AUDIO_PATTERN)}",
                user_text,
            )
        )
        if not audios:
            media_pattern = IMAGE_PATTERN * len(images)
        user_text = user_text.replace(IMAGE_PATTERN, "").replace(AUDIO_PATTERN, "")
        # Generated duplex rows already carry timestamp lines.  Remove those
        # annotations in both modes so disabling timestamps truly emits none.
        user_text = GENERATED_TIME_LINE_RE.sub("", user_text)
        timestamp_text = ""
        if self.add_timestamps:
            timestamp_seconds = round(parse_timestamp(turn.get("target_time", 0.0)))
            timestamp_text = f"<{timestamp_seconds:.1f} seconds>\n"
        user_text = user_text.strip()
        prefill_text = timestamp_text + media_pattern
        if user_text:
            prefill_text += user_text

        raw_assistant_text = str(turn.get("assistant_content") or "")
        assistant_text = (
            raw_assistant_text
            if bool(turn.get("text_chunked", False))
            else raw_assistant_text.strip()
        )
        action = str(turn.get("action") or "")
        if action == "listen":
            target_text = "<|listen|>"
        elif action in {"speak", "delegate"}:
            expected_prefix = "<|delegate|>" if action == "delegate" else "<|speak|>"
            if not assistant_text.startswith(expected_prefix):
                assistant_text = expected_prefix + assistant_text
            target_text = assistant_text
            if bool(turn.get("text_chunked", False)):
                chunk_index = int(turn.get("text_chunk_index", -1))
                chunk_count = int(turn.get("text_chunk_count", 0))
                if chunk_count <= 0 or not 0 <= chunk_index < chunk_count:
                    raise ValueError(f"invalid text chunk index/count in turn {turn.get('id')!r}")
                expected_final = chunk_index == chunk_count - 1
                if bool(turn.get("text_chunk_is_final")) != expected_final:
                    raise ValueError(f"text chunk final marker mismatch in turn {turn.get('id')!r}")
                if target_text.endswith("<|chunk_eos|>"):
                    has_turn_eos = target_text.endswith("<|turn_eos|><|chunk_eos|>")
                    if has_turn_eos != expected_final:
                        raise ValueError(
                            f"turn_eos placement does not match final text chunk in "
                            f"turn {turn.get('id')!r}"
                        )
                else:
                    target_text += (
                        "<|turn_eos|><|chunk_eos|>" if expected_final else "<|chunk_eos|>"
                    )
            elif not target_text.endswith("<|chunk_eos|>"):
                if action != "delegate" and not target_text.endswith("<|turn_eos|>"):
                    target_text += "<|turn_eos|>"
                target_text += "<|chunk_eos|>"
        else:
            raise ValueError(f"Unsupported duplex action {action!r} in turn {turn.get('id')!r}")

        # All audio segments in this unit belong to the same user content, just
        # as model.chat marks them with one message/part id during evaluation.
        return (
            f"<unit>{prefill_text}{target_text}</unit>",
            images,
            image_max_slice_nums,
            audios,
            [0] * len(audios),
        )

    def _duplex_texts_and_media(
        self,
        features: Sequence[dict[str, Any]],
    ) -> tuple[
        list[str],
        list[list[Image.Image]],
        list[list[int]],
        list[list[np.ndarray]],
        list[list[int]] | None,
    ]:
        texts: list[str] = []
        images_list: list[list[Image.Image]] = []
        image_max_slice_nums_list: list[list[int]] = []
        audios_list: list[list[np.ndarray]] = []
        audio_parts_list: list[list[int]] = []
        for feature in features:
            if "turns" not in feature:
                raise ValueError("VideoCollator requires trajectory features with 'turns'")
            unit_texts: list[str] = []
            sample_images: list[Image.Image] = []
            sample_image_max_slice_nums: list[int] = []
            sample_audios: list[np.ndarray] = []
            sample_audio_parts: list[int] = []
            for turn in feature["turns"]:
                tool_content = turn.get("tool_content_before")
                context_event = turn.get("context_event")
                if tool_content is not None and context_event is not None:
                    raise ValueError(
                        f"turn {turn.get('id')!r} has both tool_content_before and context_event"
                    )
                if context_event is not None:
                    unit_texts.append(str(context_event))
                elif tool_content is not None:
                    unit_texts.append(f"<|im_start|>tool\n{tool_content}<|im_end|>\n")
                unit_text, unit_images, unit_image_max_slice_nums, unit_audios, unit_audio_parts = (
                    self._duplex_unit_text(turn)
                )
                unit_texts.append(unit_text)
                sample_images.extend(unit_images)
                sample_image_max_slice_nums.extend(unit_image_max_slice_nums)
                # content positions are only used by stream-input extraction;
                # preserve a monotonically increasing modality position.
                base_part = len(sample_images) + len(sample_audios) - len(unit_images)
                sample_audios.extend(unit_audios)
                sample_audio_parts.extend(base_part + part for part in unit_audio_parts)
            system_prefix = self._duplex_system_prefix(
                feature.get("system"),
                feature.get("system_append"),
            )
            texts.append(system_prefix + "".join(unit_texts))
            images_list.append(sample_images)
            image_max_slice_nums_list.append(sample_image_max_slice_nums)
            audios_list.append(sample_audios)
            audio_parts_list.append(sample_audio_parts)
        return (
            texts,
            images_list,
            image_max_slice_nums_list,
            audios_list,
            (audio_parts_list if any(audio_parts_list) else None),
        )

    @staticmethod
    def _find_token(ids: Sequence[int], token_id: int, start: int, end: int) -> int:
        for pos in range(max(0, start), min(len(ids), end)):
            if int(ids[pos]) == token_id:
                return pos
        return -1

    def _collate_duplex_trajectory_features(
        self, features: Sequence[dict[str, Any]]
    ) -> dict[str, Any]:
        import torch

        full_texts, full_images_list, full_image_max_slice_nums, audios_list, audio_parts = (
            self._duplex_texts_and_media(features)
        )
        full_inputs = self._texts_to_inputs(
            full_texts,
            full_images_list,
            image_max_slice_nums=full_image_max_slice_nums,
            audios_list=audios_list,
            audio_parts=audio_parts,
        )
        dropped_mask = full_inputs.pop("_max_length_dropped_mask")
        full_inputs.pop("_raw_input_lengths")
        input_ids = full_inputs["input_ids"]
        labels = torch.full_like(input_ids, IGNORE_INDEX, dtype=torch.int64)
        delegate_payload_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        loss_weights = torch.ones_like(input_ids, dtype=torch.float32)
        turn_records: list[dict[str, Any]] = []

        unpadded_lens = [int(x) for x in full_inputs["attention_mask"].sum(dim=1).tolist()]
        seq_len = int(input_ids.shape[1])

        for row_idx, feature in enumerate(features):
            if dropped_mask[row_idx]:
                continue
            unpadded_len = unpadded_lens[row_idx]
            pad = seq_len - unpadded_len
            ids = [int(x) for x in input_ids[row_idx, pad : pad + unpadded_len].tolist()]
            search_pos = 0

            for local_turn_idx, turn in enumerate(feature["turns"]):
                unit_start = self._find_token(ids, self.unit_id, search_pos, len(ids))
                if unit_start < 0:
                    break  # right truncation removed this and all later units
                unit_end = self._find_token(ids, self.unit_end_id, unit_start + 1, len(ids))
                scan_end = unit_end if unit_end >= 0 else len(ids)
                action = str(turn.get("action") or "")
                expected_action_id = {
                    "listen": self.listen_id,
                    "speak": self.speak_id,
                    "delegate": self.delegate_id,
                }.get(action)
                if expected_action_id is None:
                    raise ValueError(
                        f"Unsupported duplex action {action!r} in turn {turn.get('id')!r}"
                    )
                action_input_pos = self._find_token(
                    ids, expected_action_id, unit_start + 1, scan_end
                )
                if action_input_pos < 0:
                    break  # action itself was truncated
                if action_input_pos == 0:
                    raise ValueError("Duplex action cannot be the first token in a sequence")

                target_complete = True
                if action == "listen":
                    target_input_end = action_input_pos + 1
                else:
                    chunk_eos_pos = self._find_token(
                        ids, self.chunk_eos_id, action_input_pos + 1, scan_end
                    )
                    turn_eos_pos = self._find_token(
                        ids, self.turn_eos_id, action_input_pos + 1, scan_end
                    )
                    is_nonfinal_text_chunk = bool(turn.get("text_chunked", False)) and not bool(
                        turn.get("text_chunk_is_final", False)
                    )
                    if (
                        action == "delegate"
                        and chunk_eos_pos >= 0
                        or is_nonfinal_text_chunk
                        and chunk_eos_pos >= 0
                        and turn_eos_pos < 0
                    ):
                        target_input_end = chunk_eos_pos + 1
                    elif turn_eos_pos < 0 or chunk_eos_pos != turn_eos_pos + 1:
                        target_input_end = scan_end
                        target_complete = False
                    else:
                        target_input_end = chunk_eos_pos + 1

                # Pre-shift labels because train_text_policy_fsdp._stream_focal_loss
                # compares logits and labels at the same positions without shifting.
                label_start = action_input_pos - 1
                label_end = target_input_end - 1
                labels[row_idx, pad + label_start : pad + label_end] = input_ids[
                    row_idx, pad + action_input_pos : pad + target_input_end
                ].long()

                if action == "delegate":
                    self.mark_delegate_payload(
                        labels,
                        delegate_payload_mask,
                        row_idx,
                        pad + label_start,
                        pad + label_end,
                    )

                action_label_pos = pad + label_start
                if action == "listen":
                    loss_weights[row_idx, action_label_pos] = self.listen_weight
                elif action == "speak":
                    loss_weights[row_idx, action_label_pos] = self.speak_weight
                else:
                    loss_weights[row_idx, action_label_pos] = self.delegate_weight

                original_turn_index = turn.get("turn_index", local_turn_idx)
                segment_start = turn.get("speak_segment_start")
                segment_end = turn.get("speak_segment_end")
                if action == "speak" and self.speak_boundary_weight > 0:
                    try:
                        original_turn_int = int(original_turn_index)
                        segment_start_int = int(segment_start)
                        segment_end_int = int(segment_end)
                    except (TypeError, ValueError):
                        pass
                    else:
                        valid_segment_end = min(segment_start_int + 1, segment_end_int)
                        if segment_start_int <= original_turn_int <= valid_segment_end:
                            loss_weights[row_idx, action_label_pos] = self.speak_boundary_weight

                turn_records.append(
                    {
                        "row_idx": row_idx,
                        "label_pos": action_label_pos,
                        "turn_index": local_turn_idx,
                        "local_turn_index": local_turn_idx,
                        "original_turn_index": original_turn_index,
                        "gold_action": action,
                        "text_chunked": bool(turn.get("text_chunked", False)),
                        "text_chunk_index": turn.get("text_chunk_index"),
                        "text_chunk_count": turn.get("text_chunk_count"),
                        "text_chunk_is_final": turn.get("text_chunk_is_final"),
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
        full_inputs["_batch_sample_count"] = len(features)
        full_inputs["_dropped_max_length_count"] = sum(dropped_mask)
        full_inputs["_dropped_max_length_indices"] = [
            idx for idx, dropped in enumerate(dropped_mask) if dropped
        ]
        if self.return_loss_weights:
            full_inputs["loss_weights"] = loss_weights
        return full_inputs

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return self._collate_duplex_trajectory_features(features)
