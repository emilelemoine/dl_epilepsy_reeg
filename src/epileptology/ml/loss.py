#!/usr/bin/env ipython
import torch
from torch.nn import functional as F
from torch.nn.modules.loss import _Loss
from einops import rearrange


def _reduction(loss: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    if reduction == "none":
        return loss
    elif reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    raise ValueError(
        f"`reduction` = {reduction} is not valid. Use 'none', 'mean' or 'sum'."
    )


def nll_logistic_hazard(
    phi: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """Negative log-likelihood of the discrete time hazard parametrized model LogisticHazard [1].

    Arguments:
        phi {torch.tensor} -- Estimates in (-inf, inf), where hazard = sigmoid(phi).
        target: first column represents event times as indices, second column represents
            indicator for event (1.) or censoring (0.)
        reduction {string} -- How to reduce the loss.
            'none': No reduction.
            'mean': Mean of tensor.
            'sum: sum.

    Returns:
        torch.tensor -- The negative log-likelihood.

    References:
    [1] Håvard Kvamme and Ørnulf Borgan. Continuous and Discrete-Time Survival Prediction
        with Neural Networks. arXiv preprint arXiv:1910.06724, 2019.
        https://arxiv.org/pdf/1910.06724.pdf
    """

    events = target[:, 1]
    idx_durations = target[:, 0]

    if phi.shape[1] <= idx_durations.max():
        raise ValueError(
            f"Network output `phi` is too small for `idx_durations`."
            + f" Need at least `phi.shape[1] = {idx_durations.max().item()+1}`,"
            + f" but got `phi.shape[1] = {phi.shape[1]}`"
        )
    if events.dtype is not torch.float:
        events = events.float()
    events = events.view(-1, 1)
    idx_durations = idx_durations.view(-1, 1)
    y_bce = torch.zeros_like(phi).scatter(1, idx_durations, events)
    bce = F.binary_cross_entropy_with_logits(phi, y_bce, reduction="none")
    loss = bce.cumsum(1).gather(1, idx_durations).view(-1)
    return _reduction(loss, reduction)


class NLLLogisticHazardLoss(_Loss):
    """Negative log-likelihood of the hazard parametrization model.
    See `loss.nll_logistic_hazard` for details.

    Arguments:
        reduction {string} -- How to reduce the loss.
            'none': No reduction.
            'mean': Mean of tensor.
            'sum: sum.

    Returns:
        torch.tensor -- The negative log-likelihood.
    """

    def forward(self, phi: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return nll_logistic_hazard(phi, target, "mean")
