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

from typing import Iterable

import torch

from alpamayo_r1.geometry import coordinates
from alpamayo_r1.metrics.metric_utils import summarize_metric

def compute_ade(
    pred_xyz: torch.Tensor,
    gt_xyz: torch.Tensor,
    timestep_horizon: int | None = None,
    only_xy: bool = True,
) -> torch.Tensor:
    diff = pred_xyz - gt_xyz[:, None, None, :, :]
    if only_xy:
        diff = diff[..., :2]
    l2 = torch.linalg.norm(diff, ord=2, dim=-1)
    if timestep_horizon is not None:
        if timestep_horizon > l2.shape[-1]:
            raise ValueError(f"{timestep_horizon=} must be less than {l2.shape[-1]=}")
        l2 = l2[..., :timestep_horizon]
    return l2.mean(dim=-1)

def compute_minade(
    pred_xyz: torch.Tensor,
    gt_xyz: torch.Tensor,
    disable_summary: bool = False,
    timestep_horizons: Iterable[int] = [5, 10, 30, 50],
    only_xy: bool = True,
    time_step: float = 0.1,
) -> dict[str, torch.Tensor]:
    _, N, _, T, _ = pred_xyz.shape
    valid_horizons = [t for t in timestep_horizons if t <= T]

    diff = pred_xyz - gt_xyz[:, None, None, :, :]
    if only_xy:
        diff = diff[..., :2]
    l2 = torch.linalg.norm(diff, ord=2, dim=-1)
    idx = l2.mean(dim=-1).argmin(dim=2)
    min_diff = torch.take_along_dim(l2, idx[:, :, None, None], dim=2)
    min_diff = min_diff.squeeze(2)

    out = {"min_ade": min_diff.mean(dim=2)}
    for t in valid_horizons:
        min_ade_t = min_diff[:, :, :t].mean(dim=2)
        out[f"min_ade/by_t={t * time_step:.1f}"] = min_ade_t
    return summarize_metric(out, disable_summary)

def compute_grouped_corner_distance(
    pred_xyz: torch.Tensor,
    pred_rot: torch.Tensor,
    gt_xyz: torch.Tensor,
    gt_rot: torch.Tensor,
    dims: torch.Tensor,
    disable_summary: bool = False,
) -> dict[str, torch.Tensor]:
    _, N = pred_xyz.shape[:2]
    corner_pred = coordinates.xyzrot_to_corners(
        pred_xyz,
        pred_rot,
        dims.view(1, 1, 1, 1, 3),
    )
    corner_gt = coordinates.xyzrot_to_corners(
        gt_xyz,
        gt_rot,
        dims.view(1, 1, 3),
    )
    distance = (corner_pred - corner_gt[:, None, None]).norm(dim=-1)
    distance = distance.min(dim=2)[0].mean(dim=(2, 3))
    if disable_summary or (N == 1):
        return {"corner_distance": distance.mean(dim=1)}
    else:
        return summarize_metric({"corner_distance": distance})
