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

import einops
import numpy as np
import torch

class DeltaTrajectoryTokenizer:

    def __init__(
        self,
        ego_xyz_min: tuple[float, float, float] = (-4, -4, -10),
        ego_xyz_max: tuple[float, float, float] = (4, 4, 10),
        ego_yaw_min: float = -np.pi,
        ego_yaw_max: float = np.pi,
        num_bins: int = 1000,
        predict_yaw: bool = False,
        load_weights: bool = False,
    ):
        self.ego_xyz_min = ego_xyz_min
        self.ego_xyz_max = ego_xyz_max
        self.num_bins = num_bins
        self._predict_yaw = predict_yaw
        self.ego_yaw_min = ego_yaw_min
        self.ego_yaw_max = ego_yaw_max

    @property
    def vocab_size(self) -> int:
        return self.num_bins

    def encode(
        self,
        hist_xyz: torch.Tensor,
        hist_rot: torch.Tensor,
        fut_xyz: torch.Tensor,
        fut_rot: torch.Tensor,
        hist_tstamp: torch.Tensor | None = None,
        fut_tstamp: torch.Tensor | None = None,
    ) -> torch.LongTensor:
        del hist_xyz, hist_rot, hist_tstamp, fut_tstamp
        xyz = torch.nn.functional.pad(fut_xyz, [0, 0, 1, 0, 0, 0])
        xyz = xyz[:, 1:] - xyz[:, :-1]
        ego_xyz_max = torch.tensor(self.ego_xyz_max, dtype=xyz.dtype, device=xyz.device)
        ego_xyz_min = torch.tensor(self.ego_xyz_min, dtype=xyz.dtype, device=xyz.device)
        xyz = (xyz - ego_xyz_min) / (ego_xyz_max - ego_xyz_min)
        xyz = (xyz * (self.num_bins - 1)).round().long()
        xyz = xyz.clamp(0, self.num_bins - 1)
        if not self._predict_yaw:
            return einops.rearrange(xyz, "b n m -> b (n m)")
        yaw = torch.atan2(fut_rot[..., 0, 1], fut_rot[..., 0, 0])

        yaw_padded = torch.nn.functional.pad(yaw, [1, 0, 0, 0])
        delta_yaw = yaw_padded[:, 1:] - yaw_padded[:, :-1]

        delta_yaw = torch.atan2(torch.sin(delta_yaw), torch.cos(delta_yaw))

        delta_yaw = (delta_yaw - self.ego_yaw_min) / (self.ego_yaw_max - self.ego_yaw_min)
        delta_yaw = (delta_yaw * (self.num_bins - 1)).round().long()
        delta_yaw = delta_yaw.clamp(0, self.num_bins - 1)

        xyzw = torch.cat([xyz, delta_yaw.unsqueeze(-1)], dim=-1)
        return einops.rearrange(xyzw, "b n m -> b (n m)")

    def decode(
        self,
        hist_xyz: torch.Tensor,
        hist_rot: torch.Tensor,
        tokens: torch.LongTensor,
        hist_tstamp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        del hist_tstamp
        m = 4 if self._predict_yaw else 3
        xyzw = einops.rearrange(tokens, "b (n m) -> b n m", m=m).to(hist_xyz.dtype)
        xyz = xyzw[..., :3]
        xyz = xyz / (self.num_bins - 1)
        ego_xyz_max = torch.tensor(self.ego_xyz_max, dtype=xyz.dtype, device=xyz.device)
        ego_xyz_min = torch.tensor(self.ego_xyz_min, dtype=xyz.dtype, device=xyz.device)
        xyz = xyz * (ego_xyz_max - ego_xyz_min) + ego_xyz_min
        fut_xyz = torch.cumsum(xyz, dim=1)
        if not self._predict_yaw:
            xyz_cpu = fut_xyz.cpu().numpy().astype(float)
            fut_rot = get_yaw_rotation_matrices(xyz_cpu)
            fut_rot = torch.tensor(fut_rot, device=fut_xyz.device, dtype=fut_xyz.dtype)
            return fut_xyz, fut_rot, None
        yaw_tokens = xyzw[..., 3]
        yaw = yaw_tokens.float() / (self.num_bins - 1)
        yaw = yaw * (self.ego_yaw_max - self.ego_yaw_min) + self.ego_yaw_min
        yaw = torch.cumsum(yaw, dim=1)

        cos_yaw = torch.cos(yaw)
        sin_yaw = torch.sin(yaw)
        zeros = torch.zeros_like(cos_yaw)
        ones = torch.ones_like(cos_yaw)

        fut_rot = torch.stack(
            [
                torch.stack([cos_yaw, -sin_yaw, zeros], dim=-1),
                torch.stack([sin_yaw, cos_yaw, zeros], dim=-1),
                torch.stack([zeros, zeros, ones], dim=-1),
            ],
            dim=-2,
        ).to(device=hist_rot.device, dtype=hist_rot.dtype)
        return fut_xyz, fut_rot, None

def get_yaw_rotation_matrices(trajectory, window_size=10, poly_order=3):
    B, N = trajectory.shape[:2]
    rotation_matrices = []

    for b in range(B):
        traj_batch = trajectory[b]
        batch_matrices = []
        batch_yaws = []

        for i in range(N):
            start_idx = max(0, i - window_size // 2)
            end_idx = min(N, start_idx + window_size)

            if end_idx - start_idx < window_size:
                start_idx = max(0, end_idx - window_size)

            window_points = traj_batch[start_idx:end_idx]

            t = np.arange(len(window_points))

            x_coeffs = np.polyfit(t, window_points[:, 0], poly_order)
            y_coeffs = np.polyfit(t, window_points[:, 1], poly_order)

            center_t = min(i - start_idx, window_size - 1)
            x_deriv = np.polyder(x_coeffs)
            y_deriv = np.polyder(y_coeffs)

            dx = np.polyval(x_deriv, center_t)
            dy = np.polyval(y_deriv, center_t)

            yaw = np.arctan2(dy, dx)
            batch_yaws.append(yaw)

            cos_yaw = np.cos(yaw)
            sin_yaw = np.sin(yaw)
            rotation_matrix = np.array([[cos_yaw, -sin_yaw, 0], [sin_yaw, cos_yaw, 0], [0, 0, 1]])

            batch_matrices.append(rotation_matrix)

        rotation_matrices.append(batch_matrices)

    return np.array(rotation_matrices)
