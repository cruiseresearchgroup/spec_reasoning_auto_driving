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

import logging

import torch
from transformers import AutoTokenizer, StoppingCriteria

logger = logging.getLogger(__name__)

def to_special_token(token: str) -> str:
    return "<|" + token + "|>"

def extract_traj_tokens(
    output_tokens: torch.Tensor,
    special_token_ids: dict[str, int],
    tokens_per_future_traj: int,
    future_token_start_idx: int,
    traj_tokenizer_vocab_size: int,
) -> torch.Tensor:
    batch_size, seq_len = output_tokens.shape
    device = output_tokens.device

    traj_tokens = torch.zeros(
        (batch_size, tokens_per_future_traj), dtype=output_tokens.dtype, device=device
    )

    end_mask = output_tokens == special_token_ids["traj_future_end"]
    end_positions = torch.where(
        end_mask.any(dim=1),
        end_mask.int().argmax(dim=1),
        torch.full((batch_size,), seq_len, dtype=torch.long, device=device),
    )

    start_mask = output_tokens == special_token_ids["traj_future_start"]
    start_mask_reversed = torch.flip(start_mask, dims=[1])
    last_start_positions_reversed = start_mask_reversed.int().argmax(dim=1)
    start_positions = seq_len - 1 - last_start_positions_reversed
    start_positions = torch.where(
        start_mask.any(dim=1),
        start_positions,
        torch.full((batch_size,), -1, dtype=torch.long, device=device),
    )

    range_tensor = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
    valid_mask = (range_tensor > start_positions.unsqueeze(1)) & (
        range_tensor < end_positions.unsqueeze(1)
    )
    extracted_tokens = torch.where(valid_mask, output_tokens, torch.zeros_like(output_tokens))

    n_valid_tokens = valid_mask.sum(dim=1)
    mismatch_mask = n_valid_tokens != tokens_per_future_traj
    if mismatch_mask.any():
        for idx in mismatch_mask.nonzero(as_tuple=True)[0]:
            logger.warning(
                f"Batch {idx}: Number of tokens is not equal to the expected number. "
                f"Expected: {tokens_per_future_traj}, Got: {n_valid_tokens[idx].item()}."
            )

    cumsum_indices = torch.cumsum(valid_mask.int(), dim=1) - 1
    output_mask = valid_mask & (cumsum_indices < tokens_per_future_traj)

    if output_mask.any():
        batch_indices = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, seq_len)
        output_positions = cumsum_indices[output_mask]
        batch_ids = batch_indices[output_mask]
        token_values = extracted_tokens[output_mask]
        token_values = token_values - future_token_start_idx

        invalid_tokens = (token_values < 0) | (token_values > traj_tokenizer_vocab_size)
        if invalid_tokens.any():
            logger.warning(f"Invalid token ids found in {invalid_tokens.sum().item()} positions.")

        token_values = torch.clamp(token_values, min=0, max=traj_tokenizer_vocab_size - 1)
        traj_tokens[batch_ids, output_positions] = token_values

    return traj_tokens

def extract_between_special_tokens(decoded_batch: list[str], token: str) -> list[str]:
    start_token = to_special_token(f"{token}_start")
    end_token = to_special_token(f"{token}_end")

    out: list[str] = []
    apnd = out.append
    for s in decoded_batch:
        before_end, sep, _ = s.partition(end_token)
        if not sep:
            apnd("")
            continue
        i = before_end.rfind(start_token)
        if i != -1:
            apnd(before_end[i + len(start_token) :].strip())
        else:
            apnd(before_end.strip())
    return out

def extract_text_tokens(
    tokenizer: AutoTokenizer, output_tokens: torch.Tensor
) -> dict[str, list[str]]:
    decoded_batch = tokenizer.batch_decode(output_tokens, skip_special_tokens=False)

    extract_tokens = ["cot", "meta_action", "answer"]
    extracted_text = {}
    for token in extract_tokens:
        extracted_text[token] = extract_between_special_tokens(decoded_batch, token)
    return extracted_text

class StopAfterEOS(StoppingCriteria):

    def __init__(self, eos_token_id: int):
        self.eos_token_id = eos_token_id
        self.eos_found = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        batch_size = input_ids.shape[0]

        if self.eos_found is None:
            self.eos_found = torch.zeros(batch_size, dtype=torch.bool, device=input_ids.device)

        if self.eos_found.all():
            return True

        last_tokens = input_ids[:, -1]
        current_has_eos = last_tokens == self.eos_token_id

        self.eos_found = self.eos_found | current_has_eos
        return False

def replace_padding_after_eos(
    token_ids: torch.Tensor,
    eos_token_id: int,
    pad_token_id: int,
) -> torch.Tensor:
    batch_size, seq_len = token_ids.shape

    eos_mask = token_ids == eos_token_id

    eos_positions = torch.where(
        eos_mask,
        torch.arange(seq_len, device=token_ids.device).unsqueeze(0).expand(batch_size, -1),
        torch.tensor(seq_len, device=token_ids.device),
    )
    first_eos_pos = eos_positions.min(dim=1, keepdim=True)[0]

    position_indices = torch.arange(seq_len, device=token_ids.device).unsqueeze(0)
    mask_after = position_indices > first_eos_pos

    token_ids[mask_after] = pad_token_id
    return token_ids
