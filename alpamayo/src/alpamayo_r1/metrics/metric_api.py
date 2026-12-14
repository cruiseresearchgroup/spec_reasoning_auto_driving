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

from abc import ABC, abstractmethod
from typing import Mapping, MutableMapping
import torch

from alpamayo_r1.common import logging
from alpamayo_r1.metrics.metric_utils import apply_prefix
from alpamayo_r1.metrics import distance_metrics

EGO_VEHICLE_LWH = (4.0, 3.0, 2.0)

logger = logging.RankedLogger(__name__, rank_zero_only=False)
logger.setLevel("INFO")

class Metric(ABC):

    @abstractmethod
    def evaluate(
        self,
        model,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        ...

class ReasoningSampler(Metric):

    def __init__(
        self,
        top_p: float = 0.98,
        temperature: float = 0.6,
        num_traj_samples: int = 6,
        num_traj_sets: int = 1,
        prefix: str = "",
        max_generation_length: int = 256,
        traj_only_generation: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        self.top_p = top_p
        self.temperature = temperature
        self.num_traj_samples = num_traj_samples
        self.num_traj_sets = num_traj_sets
        self.prefix = prefix
        self.max_generation_length = max_generation_length
        self.kwargs = kwargs if kwargs is not None else {}

    def evaluate(
        self,
        model,
        data_batch: Mapping[str, torch.Tensor],
        output_batch: MutableMapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        pred_xyz, pred_rot = model.sample_trajectories_from_data(
            data=data_batch,
            num_traj_samples=self.num_traj_samples,
            num_traj_sets=self.num_traj_sets,
            top_p=self.top_p,
            temperature=self.temperature,
            traj_only_generation=False,
            max_generation_length=self.max_generation_length,
            return_extra=False,
            **self.kwargs,
        )

        output_batch.update(
            apply_prefix(
                self.prefix,
                {
                    "pred_xyz": pred_xyz,
                    "pred_rot": pred_rot,
                },
            )
        )

        output_batch.update(
            {
                "absolute_timestamps": data_batch.get("absolute_timestamps", None),
                "relative_timestamps": data_batch.get("relative_timestamps", None),
                "ego_history_xyz": data_batch.get("ego_history_xyz", None),
                "ego_history_rot": data_batch.get("ego_history_rot", None),
                "ego_future_xyz": data_batch.get("ego_future_xyz", None),
                "ego_future_rot": data_batch.get("ego_future_rot", None),
            }
        )
        return {}

class DistanceMetrics(Metric):

    def __init__(
        self,
        prefix: str = "",
        time_step: float = 0.1,
    ):
        self.prefix = prefix
        self.time_step = time_step

    def evaluate(
        self,
        model: torch.nn.Module | None,
        data_batch: Mapping[str, torch.Tensor],
        output_batch: MutableMapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        del model

        if self.prefix + "pred_xyz" not in output_batch:
            logger.warning(f"No predictions with prefix {self.prefix} found in output_batch.")
            return {}

        pred_xyz = output_batch[self.prefix + "pred_xyz"]
        pred_rot = output_batch[self.prefix + "pred_rot"]

        num_traj_sets = pred_xyz.shape[1]

        if data_batch["ego_future_xyz"].shape[1] > 1:
            logger.info("Multiple traj group provided, only evaluating the last one.")
        gt_xyz = data_batch["ego_future_xyz"][:, -1]
        gt_rot = data_batch["ego_future_rot"][:, -1]

        timestep_horizons_in_seconds = [0.5, 1, 3, 5]
        timestep_horizons = [int(t / self.time_step) for t in timestep_horizons_in_seconds]

        metric_dict = distance_metrics.compute_minade(
            pred_xyz,
            gt_xyz,
            disable_summary=(num_traj_sets == 1),
            timestep_horizons=timestep_horizons,
            time_step=self.time_step,
        )

        sample_ade = distance_metrics.compute_ade(pred_xyz, gt_xyz)
        output_batch.update({self.prefix + "sample_ade": sample_ade})

        logprob = torch.zeros_like(pred_xyz[..., 0])

        idx = logprob.sum(dim=-1).argmax(dim=-1)
        top_xyz = torch.take_along_dim(pred_xyz, idx[..., None, None, None], dim=2)
        ade = distance_metrics.compute_ade(top_xyz, gt_xyz).squeeze(2).mean(-1)
        metric_dict.update({"ade": ade})
        timestep_horizon = int(3.0 / self.time_step)
        if timestep_horizon <= pred_xyz.shape[3]:
            ade_3s = (
                distance_metrics.compute_ade(top_xyz, gt_xyz, timestep_horizon=timestep_horizon)
                .squeeze(2)
                .mean(-1)
            )
            metric_dict.update({"ade/by_t=3.0": ade_3s})

        metric_dict.update(
            distance_metrics.compute_grouped_corner_distance(
                pred_xyz,
                pred_rot,
                gt_xyz,
                gt_rot,
                torch.tensor(EGO_VEHICLE_LWH, dtype=torch.float32, device=gt_xyz.device),
                disable_summary=(num_traj_sets == 1),
            )
        )

        return apply_prefix(self.prefix, metric_dict)
