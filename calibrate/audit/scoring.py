"""Target-token NLL scoring shared by the Q-Former audits.

`_condition_nll_from_ids` scores the target tokens of `[context | target]` with
`logits_to_keep=|Y|+1` and an fp32 cross entropy; the drift, raw-text and 2K
raw audits all use it so their Recent/FullRawWindow arms agree exactly.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_ce(logits: torch.Tensor, target_ids: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
    losses = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        target_ids.reshape(-1),
        reduction="none",
    ).view_as(target_ids)
    return (losses * target_mask).sum() / target_mask.sum().clamp_min(1)


def _condition_nll_from_ids(
    *,
    model: nn.Module,
    context_ids: torch.Tensor,
    context_mask: torch.Tensor,
    target_ids: torch.Tensor,
    target_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    target_length = target_ids.shape[1]
    full_ids = torch.cat((context_ids, target_ids), dim=1)
    attention_mask = torch.cat((context_mask.long(), target_mask.long()), dim=1)
    logits = model(
        input_ids=full_ids,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
        logits_to_keep=target_length + 1,
    ).logits[:, :-1]
    return masked_ce(logits, target_ids, target_mask), logits
