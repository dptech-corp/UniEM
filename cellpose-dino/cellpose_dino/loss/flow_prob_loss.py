from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn


@dataclass
class FlowProbLossConfig:
    flow_loss_type: str = "MSELoss"
    flow_loss_weight: float = 0.5
    flow_mask_on_empty: bool = True
    prob_loss_type: str = "BCEWithLogitsLoss"
    prob_loss_weight: float = 1.0


class FlowProbLoss(nn.Module):
    """Flow + cell probability losses used by cellpose-style heads."""

    def __init__(self, config: FlowProbLossConfig | None = None):
        super().__init__()
        self.config = config or FlowProbLossConfig()
        self.flow_loss = getattr(nn, self.config.flow_loss_type)(reduction="none")
        self.prob_loss = getattr(nn, self.config.prob_loss_type)(reduction="none")

    def compute_flow_loss(
        self,
        flow_pred: torch.Tensor,
        flow_gt: torch.Tensor,
        mask_gt: torch.Tensor,
    ) -> torch.Tensor:
        loss = self.flow_loss(flow_pred, flow_gt * 5)
        if self.config.flow_mask_on_empty:
            mask = (mask_gt > 0.5).float()
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)
            loss = loss * mask.repeat(1, 2, 1, 1)
        return loss.mean() * self.config.flow_loss_weight

    def compute_prob_loss(
        self,
        prob_pred: torch.Tensor,
        mask_gt: torch.Tensor,
    ) -> torch.Tensor:
        mask = (mask_gt > 0.5).float()
        loss = self.prob_loss(prob_pred.squeeze(1), mask.squeeze(1))
        return loss.mean() * self.config.prob_loss_weight

    def forward(
        self,
        flow_pred: torch.Tensor,
        prob_pred: torch.Tensor,
        flow_gt: torch.Tensor,
        mask_gt: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        return {
            "flow_loss": self.compute_flow_loss(flow_pred, flow_gt, mask_gt),
            "prob_loss": self.compute_prob_loss(prob_pred, mask_gt),
        }
