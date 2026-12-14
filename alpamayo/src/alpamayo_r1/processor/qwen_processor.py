# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from functools import partial
from typing import Any, Callable

import torch
from transformers import AutoProcessor

from alpamayo_r1.models.base_model import SPECIAL_TOKENS, TRAJ_TOKEN
from alpamayo_r1.chat_template.conversation import build_conversation
from alpamayo_r1.utils.get_label_mask import get_label_mask, get_role_eos_mask

def sort_images_by_camera_ids(
    image_frames: torch.Tensor,
    camera_indices: torch.Tensor,
    relative_timestamps: torch.Tensor | None = None,
    return_camera_ids: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    sorted_indices = torch.argsort(camera_indices, stable=True)
    sorted_image_frames = image_frames[sorted_indices]

    result: list[torch.Tensor] = [sorted_image_frames]
    if return_camera_ids:
        result.append(camera_indices[sorted_indices])
    if relative_timestamps is not None:
        result.append(relative_timestamps[sorted_indices])

    if len(result) == 1:
        return result[0]
    return tuple(result)

def basic_collation_fn(batch, unstackable_keys: list[str] = []):
    stackable = {k: isinstance(v, torch.Tensor) for k, v in batch[0].items()}

    for k in unstackable_keys:
        if k in stackable:
            stackable[k] = False

    out = {
        k: (torch.stack([row[k] for row in batch]) if stackable[k] else [row[k] for row in batch])
        for k in stackable
    }

    return out

class QwenProcessor:

    def __init__(
        self,
        vlm_name_or_path: str,
        traj_vocab_size: int | None = None,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        include_camera_ids: bool = False,
        include_frame_nums: bool = False,
    ) -> None:
        self.vlm_name_or_path = vlm_name_or_path
        self.traj_vocab_size = traj_vocab_size
        self._processor = None
        self._min_pixels = min_pixels
        self._max_pixels = max_pixels
        self.include_camera_ids = include_camera_ids
        self.include_frame_nums = include_frame_nums

    def build_processor(self) -> AutoProcessor:
        processor_kwargs = {}
        if self._min_pixels is not None:
            processor_kwargs["min_pixels"] = self._min_pixels
        if self._max_pixels is not None:
            processor_kwargs["max_pixels"] = self._max_pixels

        processor = AutoProcessor.from_pretrained(self.vlm_name_or_path, **processor_kwargs)
        tokenizer = processor.tokenizer

        if self.traj_vocab_size is not None:
            discrete_tokens = [f"<i{v}>" for v in range(self.traj_vocab_size)]
            num_new_tokens = tokenizer.add_tokens(discrete_tokens)
            assert len(discrete_tokens) == num_new_tokens
            tokenizer.traj_token_start_idx = tokenizer.convert_tokens_to_ids("<i0>")
            tokenizer.traj_token_end_idx = tokenizer.convert_tokens_to_ids(
                f"<i{self.traj_vocab_size - 1}>"
            )

        special_tokens = list(SPECIAL_TOKENS.values())
        tokenizer.add_tokens(special_tokens, special_tokens=True)

        tokenizer.traj_token_ids = {
            k: tokenizer.convert_tokens_to_ids(v) for k, v in TRAJ_TOKEN.items()
        }

        return processor

    def get_preprocess_data_fn(
        self,
        num_tokens_per_history_traj: int,
        num_tokens_per_future_traj: int,
        components_order: list[str],
        components_prompt: list[str],
        label_components: list[str],
        generation_mode: bool,
        **kwargs: Any,
    ) -> Callable[..., Any]:
        processor = self.processor
        return partial(
            self._preprocess_data,
            processor=processor,
            num_tokens_per_history_traj=num_tokens_per_history_traj,
            num_tokens_per_future_traj=num_tokens_per_future_traj,
            components_order=components_order,
            components_prompt=components_prompt,
            label_components=label_components,
            generation_mode=generation_mode,
        )

    def collate_fn(self, data: list[dict[str, Any]], padding_side: str = "left") -> dict[str, Any]:
        batched_data: dict[str, Any] = basic_collation_fn(data, unstackable_keys=["image_frames"])

        tokenized_data = {}
        for k in batched_data["tokenized_data"][0].keys():
            if k not in ["text"]:
                tokenized_data[k] = torch.cat([row[k] for row in batched_data["tokenized_data"]])

        batch_text = [instance["text"] for instance in batched_data["tokenized_data"]]
        processed_inputs = self.processor.tokenizer(
            batch_text, return_tensors="pt", padding_side=padding_side, padding=True
        )
        tokenized_data.update(processed_inputs)
        batched_data["tokenized_data"] = tokenized_data

        label_components = batched_data["label_components"][0]
        assert all(l_i == label_components for l_i in batched_data["label_components"]), (
            "label_components is not the same for all instances in the batch."
        )

        generation_mode = batched_data["generation_mode"][0]
        assert all(g_i == generation_mode for g_i in batched_data["generation_mode"]), (
            "generation_mode is not the same for all instances in the batch."
        )

        if not generation_mode:
            batched_data["labels_mask"] = get_label_mask(
                input_ids=tokenized_data["input_ids"],
                tokenizer=self.processor.tokenizer,
                label_components=label_components,
            )

            eos_mask_assistant = get_role_eos_mask(
                input_ids=tokenized_data["input_ids"],
                tokenizer=self.processor.tokenizer,
                bos_token="<|im_start|>",
                eos_token="<|im_end|>",
                role="assistant",
            )
            batched_data["labels_mask"] |= eos_mask_assistant
        else:
            batched_data["labels_mask"] = torch.zeros_like(
                tokenized_data["input_ids"],
                dtype=torch.bool,
                device=tokenized_data["input_ids"].device,
            )

        return batched_data

    def _preprocess_data(
        self,
        data: dict[str, Any],
        processor: AutoProcessor,
        num_tokens_per_history_traj: int,
        num_tokens_per_future_traj: int,
        components_order: list[str],
        components_prompt: list[str],
        label_components: list[str],
        generation_mode: bool,
    ) -> dict[str, Any]:
        images, camera_ids, sorted_ts = sort_images_by_camera_ids(
            data["image_frames"],
            data["camera_indices"],
            relative_timestamps=data["relative_timestamps"],
            return_camera_ids=True,
        )
        data["relative_timestamps"] = sorted_ts

        data["image_frames"] = images
        data["camera_indices"] = camera_ids
        data["label_components"] = label_components
        data["generation_mode"] = generation_mode

        messages = build_conversation(
            data=data,
            num_tokens_per_history_traj=num_tokens_per_history_traj,
            num_tokens_per_future_traj=num_tokens_per_future_traj,
            components_order=components_order,
            components_prompt=components_prompt,
            generation_mode=generation_mode,
            include_camera_ids=self.include_camera_ids,
            camera_ids=camera_ids,
            include_frame_nums=self.include_frame_nums,
        )
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            continue_final_message=generation_mode,
        )

        if images.dtype == torch.uint8:
            images_for_vlm = images.float() / 255.0
        else:
            images_for_vlm = images.float()
        image_inputs = processor.image_processor(
            images=images_for_vlm.flatten(0, 1), do_rescale=False
        )

        index = 0
        merge_length = processor.image_processor.merge_size**2
        while processor.image_token in text:
            text = text.replace(
                processor.image_token,
                "<|placeholder|>" * (image_inputs["image_grid_thw"][index].prod() // merge_length),
                1,
            )
            index += 1
        text = text.replace("<|placeholder|>", processor.image_token)
        assert index == len(image_inputs["image_grid_thw"])

        tokenized_data = {"text": text, **image_inputs}
        return tokenized_data

    @property
    def processor(self) -> Any:
        if self._processor is None:
            self._processor = self.build_processor()
        return self._processor

def build_processor(
    vlm_name_or_path: str,
    traj_vocab_size: int | None = None,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    include_camera_ids: bool = False,
    include_frame_nums: bool = False,
) -> AutoProcessor:
    qwen_proc = QwenProcessor(
        vlm_name_or_path=vlm_name_or_path,
        traj_vocab_size=traj_vocab_size,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        include_camera_ids=include_camera_ids,
        include_frame_nums=include_frame_nums,
    )
    return qwen_proc.build_processor()

def get_preprocess_data_fn_from_model_config(
    components_order: list[str] = None,
    components_prompt: list[str] = None,
    label_components: list[str] = None,
    generation_mode: bool = False,
    include_camera_ids: bool = False,
    include_frame_nums: bool = False,
    model_config: Any = None,
    **kwargs: Any,
) -> Callable[..., Any]:
    qwen_proc = QwenProcessor(
        vlm_name_or_path=model_config.vlm_name_or_path,
        traj_vocab_size=model_config.traj_vocab_size,
        min_pixels=model_config.min_pixels,
        max_pixels=model_config.max_pixels,
        include_camera_ids=include_camera_ids,
        include_frame_nums=include_frame_nums,
    )
    return qwen_proc.get_preprocess_data_fn(
        num_tokens_per_history_traj=model_config.tokens_per_history_traj,
        num_tokens_per_future_traj=model_config.tokens_per_future_traj,
        components_order=components_order,
        components_prompt=components_prompt,
        label_components=label_components,
        generation_mode=generation_mode,
        **kwargs,
    )

def collate_fn_from_model_config(
    data: list[dict[str, Any]],
    model_config=None,
    padding_side: str = "left",
    include_camera_ids: bool = False,
    include_frame_nums: bool = False,
) -> dict[str, Any]:
    qwen_proc = QwenProcessor(
        vlm_name_or_path=model_config.vlm_name_or_path,
        traj_vocab_size=model_config.traj_vocab_size,
        min_pixels=model_config.min_pixels,
        max_pixels=model_config.max_pixels,
        include_camera_ids=include_camera_ids,
        include_frame_nums=include_frame_nums,
    )
    return qwen_proc.collate_fn(data, padding_side=padding_side)
