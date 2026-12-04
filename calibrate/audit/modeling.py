"""Masked latent-memory components for the Q-Former text-unit experiments.

The compressors in this module accept already embedded evidence with shape
``[batch, evidence_tokens, hidden_size]`` and return a fixed-size latent memory
with shape ``[batch, memory_tokens, hidden_size]``.  ``evidence_mask`` uses the
usual valid-token convention: ``True``/``1`` means that a token is evidence and
``False``/``0`` means padding.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn


Reduction = Literal["mean", "none"]


def _positive_int(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _valid_mask(mask: torch.Tensor, evidence: torch.Tensor) -> torch.Tensor:
    """Validate and normalize a valid-token mask to boolean."""
    if not isinstance(mask, torch.Tensor):
        raise TypeError(f"evidence_mask must be a Tensor, got {type(mask).__name__}")
    expected = evidence.shape[:2]
    if mask.ndim != 2 or tuple(mask.shape) != tuple(expected):
        raise ValueError(
            "evidence_mask must have shape [B, E] matching evidence; "
            f"got {tuple(mask.shape)} for evidence {tuple(evidence.shape)}"
        )
    if mask.dtype != torch.bool:
        if torch.is_floating_point(mask) and not torch.isfinite(mask).all():
            raise ValueError("evidence_mask must not contain NaN or infinity")
        if torch.any((mask != 0) & (mask != 1)):
            raise ValueError("evidence_mask values must be boolean or binary 0/1")
        mask = mask != 0
    return mask.to(device=evidence.device)


def validate_evidence_shapes(
    evidence: torch.Tensor,
    evidence_mask: torch.Tensor,
    hidden_size: int | None = None,
) -> torch.Tensor:
    """Validate evidence and return its normalized boolean valid-token mask.

    Empty evidence sequences and fully masked rows are accepted.  Q-Former
    rows with no valid evidence simply skip the cross-attention update.
    """
    if not isinstance(evidence, torch.Tensor):
        raise TypeError(f"evidence must be a Tensor, got {type(evidence).__name__}")
    if evidence.ndim != 3:
        raise ValueError(
            "evidence must have shape [B, E, H], "
            f"got rank {evidence.ndim} and shape {tuple(evidence.shape)}"
        )
    if evidence.shape[0] <= 0:
        raise ValueError("evidence batch dimension must be non-empty")
    if hidden_size is not None and evidence.shape[-1] != hidden_size:
        raise ValueError(
            f"evidence hidden size must be {hidden_size}, got {evidence.shape[-1]}"
        )
    if not torch.is_floating_point(evidence):
        raise TypeError(f"evidence must be floating point, got {evidence.dtype}")
    return _valid_mask(evidence_mask, evidence)


def validate_memory_shapes(
    memory: torch.Tensor,
    reference: torch.Tensor | None = None,
    *,
    batch_size: int | None = None,
    memory_tokens: int | None = None,
    hidden_size: int | None = None,
) -> None:
    """Validate a ``[B, M, H]`` memory tensor and optional shape peer."""
    if not isinstance(memory, torch.Tensor):
        raise TypeError(f"memory must be a Tensor, got {type(memory).__name__}")
    if memory.ndim != 3:
        raise ValueError(
            f"memory must have shape [B, M, H], got {tuple(memory.shape)}"
        )
    expected = (batch_size, memory_tokens, hidden_size)
    names = ("batch size", "memory tokens", "hidden size")
    for actual, wanted, name in zip(memory.shape, expected, names):
        if wanted is not None and actual != wanted:
            raise ValueError(f"memory {name} must be {wanted}, got {actual}")
    if reference is not None:
        if not isinstance(reference, torch.Tensor):
            raise TypeError(
                f"reference must be a Tensor, got {type(reference).__name__}"
            )
        if tuple(reference.shape) != tuple(memory.shape):
            raise ValueError(
                "memory and reference must have identical [B, M, H] shapes; "
                f"got {tuple(memory.shape)} and {tuple(reference.shape)}"
            )
        if reference.device != memory.device:
            raise ValueError("memory and reference must be on the same device")


def memory_drift(
    memory: torch.Tensor,
    reference: torch.Tensor,
    reduction: Reduction = "mean",
) -> torch.Tensor:
    """Return per-token or mean L2 drift from ``reference`` memory."""
    validate_memory_shapes(memory, reference)
    drift = torch.linalg.vector_norm(memory.float() - reference.float(), dim=-1)
    if reduction == "none":
        return drift
    if reduction == "mean":
        return drift.mean()
    raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")


def memory_cosine_similarity(
    memory: torch.Tensor,
    reference: torch.Tensor,
    reduction: Reduction = "mean",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Return per-token or mean cosine similarity to ``reference`` memory."""
    validate_memory_shapes(memory, reference)
    cosine = F.cosine_similarity(
        memory.float(), reference.float(), dim=-1, eps=eps
    )
    if reduction == "none":
        return cosine
    if reduction == "mean":
        return cosine.mean()
    raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")


# Short metric name convenient for logging code.
memory_cosine = memory_cosine_similarity


class ResidualMLPAdapter(nn.Module):
    """Residual bottleneck MLP with a zero-initialized output projection.

    Zero initialization mirrors the base trainer: at construction the adapter branch is
    exactly zero, so the enclosing ``memory + adapter(memory)`` starts as an
    identity mapping.
    """

    def __init__(self, hidden_size: int, multiplier: int = 2) -> None:
        super().__init__()
        _positive_int("hidden_size", hidden_size)
        _positive_int("multiplier", multiplier)
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size * multiplier),
            nn.GELU(),
            nn.Linear(hidden_size * multiplier, hidden_size),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        """Apply the residual adapter."""
        return memory + self.net(memory)


class QFormerBlock(nn.Module):
    """Pre-norm query self-attention, evidence cross-attention, and FFN block."""

    def __init__(
        self,
        hidden_size: int,
        heads: int,
        ffn_multiplier: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        _positive_int("hidden_size", hidden_size)
        _positive_int("heads", heads)
        _positive_int("ffn_multiplier", ffn_multiplier)
        if hidden_size % heads:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by heads ({heads})"
            )
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.hidden_size = hidden_size
        self.self_norm = nn.LayerNorm(hidden_size)
        self.self_attn = nn.MultiheadAttention(
            hidden_size, heads, dropout=dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(hidden_size)
        self.cross_attn = nn.MultiheadAttention(
            hidden_size, heads, dropout=dropout, batch_first=True
        )
        self.ffn_norm = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * ffn_multiplier),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * ffn_multiplier, hidden_size),
        )

    def forward(
        self,
        queries: torch.Tensor,
        evidence: torch.Tensor,
        evidence_mask: torch.Tensor | None = None,
        *,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Update queries while preventing attention to padded evidence.

        Exactly one of ``evidence_mask`` (``True`` means valid) and
        ``key_padding_mask`` (PyTorch convention: ``True`` means ignored) may
        be supplied.  Fully masked rows receive no cross-attention update.
        """
        if queries.ndim != 3 or queries.shape[-1] != self.hidden_size:
            raise ValueError(
                "queries must have shape [B, M, H] with "
                f"H={self.hidden_size}, got {tuple(queries.shape)}"
            )
        if evidence.ndim != 3 or evidence.shape[-1] != self.hidden_size:
            raise ValueError(
                "evidence must have shape [B, E, H] with "
                f"H={self.hidden_size}, got {tuple(evidence.shape)}"
            )
        if queries.shape[0] != evidence.shape[0]:
            raise ValueError("queries and evidence batch sizes must match")
        if evidence_mask is not None and key_padding_mask is not None:
            raise ValueError("pass evidence_mask or key_padding_mask, not both")

        if evidence_mask is not None:
            valid_mask = _valid_mask(evidence_mask, evidence)
            padding_mask = ~valid_mask
        elif key_padding_mask is not None:
            if key_padding_mask.ndim != 2 or tuple(key_padding_mask.shape) != tuple(
                evidence.shape[:2]
            ):
                raise ValueError(
                    "key_padding_mask must have shape [B, E] matching evidence"
                )
            padding_mask = key_padding_mask.to(
                device=evidence.device, dtype=torch.bool
            )
        else:
            padding_mask = torch.zeros(
                evidence.shape[:2], dtype=torch.bool, device=evidence.device
            )

        normed = self.self_norm(queries)
        queries = queries + self.self_attn(
            normed, normed, normed, need_weights=False
        )[0]

        if evidence.shape[1] > 0:
            # MultiheadAttention returns NaNs when every key in a row is
            # masked. Temporarily expose one zero sentinel and then explicitly
            # zero that row's cross-attention update.
            all_masked = padding_mask.all(dim=1)
            safe_evidence = evidence
            safe_padding_mask = padding_mask
            if all_masked.any():
                safe_evidence = evidence.clone()
                safe_padding_mask = padding_mask.clone()
                safe_evidence[all_masked, 0] = 0
                safe_padding_mask[all_masked, 0] = False
            cross_update = self.cross_attn(
                self.cross_norm(queries),
                safe_evidence,
                safe_evidence,
                key_padding_mask=safe_padding_mask,
                need_weights=False,
            )[0]
            if all_masked.any():
                cross_update = cross_update.masked_fill(
                    all_masked[:, None, None], 0
                )
            queries = queries + cross_update

        return queries + self.ffn(self.ffn_norm(queries))


class LatentCompressor(nn.Module):
    """Masked Q-Former memory compressor.

    Args:
        hidden_size: Evidence and memory embedding width.
        memory_tokens: Fixed output token count ``M``.
        layers: Number of Q-Former blocks.
        heads: Number of attention heads.
        ffn_multiplier: Q-Former FFN expansion ratio.
        adapter_multiplier: Residual adapter expansion ratio.
        dropout: Q-Former attention/FFN dropout.
        recurrent: Whether ``prev_memory`` may be supplied.
        detach_prev_memory: Detach previous memory before recurrent
            concatenation, preventing gradients across compression steps.

    The learned queries use ``Normal(0, hidden_size**-0.5)`` and the residual
    adapter's final projection starts at zero, matching the base trainer's initialization.
    """

    def __init__(
        self,
        hidden_size: int,
        memory_tokens: int,
        layers: int = 2,
        heads: int = 8,
        ffn_multiplier: int = 4,
        adapter_multiplier: int = 2,
        dropout: float = 0.0,
        recurrent: bool = True,
        detach_prev_memory: bool = False,
    ) -> None:
        super().__init__()
        _positive_int("hidden_size", hidden_size)
        _positive_int("memory_tokens", memory_tokens)
        _positive_int("layers", layers)
        _positive_int("ffn_multiplier", ffn_multiplier)
        _positive_int("adapter_multiplier", adapter_multiplier)

        self.hidden_size = hidden_size
        self.memory_tokens = memory_tokens
        self.recurrent = recurrent
        self.detach_prev_memory = detach_prev_memory

        self.queries = nn.Parameter(torch.empty(memory_tokens, hidden_size))
        nn.init.normal_(self.queries, std=hidden_size**-0.5)
        self.blocks = nn.ModuleList(
            QFormerBlock(
                hidden_size=hidden_size,
                heads=heads,
                ffn_multiplier=ffn_multiplier,
                dropout=dropout,
            )
            for _ in range(layers)
        )

        self.adapter = ResidualMLPAdapter(hidden_size, adapter_multiplier)

    def _combine_recurrent_evidence(
        self,
        evidence: torch.Tensor,
        evidence_mask: torch.Tensor,
        prev_memory: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if prev_memory is None:
            return evidence, evidence_mask
        if not self.recurrent:
            raise ValueError("prev_memory was provided but recurrent=False")
        validate_memory_shapes(
            prev_memory,
            batch_size=evidence.shape[0],
            memory_tokens=self.memory_tokens,
            hidden_size=self.hidden_size,
        )
        if not torch.is_floating_point(prev_memory):
            raise TypeError(
                f"prev_memory must be floating point, got {prev_memory.dtype}"
            )
        if prev_memory.device != evidence.device:
            raise ValueError("prev_memory and evidence must be on the same device")
        if prev_memory.dtype != evidence.dtype:
            raise ValueError("prev_memory and evidence must have the same dtype")

        if self.detach_prev_memory:
            prev_memory = prev_memory.detach()
        previous_mask = torch.ones(
            prev_memory.shape[:2], dtype=torch.bool, device=evidence.device
        )
        return (
            torch.cat((prev_memory, evidence), dim=1),
            torch.cat((previous_mask, evidence_mask), dim=1),
        )

    def forward(
        self,
        evidence: torch.Tensor,
        evidence_mask: torch.Tensor,
        prev_memory: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compress evidence into a fixed ``[B, M, H]`` latent memory.

        When ``prev_memory`` is supplied, it is treated as valid evidence and
        concatenated before the new evidence.  Padded new-evidence positions
        never participate in cross-attention.
        """
        valid_mask = validate_evidence_shapes(
            evidence, evidence_mask, self.hidden_size
        )
        combined, combined_mask = self._combine_recurrent_evidence(
            evidence, valid_mask, prev_memory
        )

        memory = self.queries.unsqueeze(0).expand(evidence.shape[0], -1, -1)
        for block in self.blocks:
            memory = block(memory, combined, combined_mask)

        memory = self.adapter(memory)
        validate_memory_shapes(
            memory,
            batch_size=evidence.shape[0],
            memory_tokens=self.memory_tokens,
            hidden_size=self.hidden_size,
        )
        return memory


class MaskedQFormer(LatentCompressor):
    """Convenience Q-Former compressor with learned memory queries."""

    def __init__(
        self,
        hidden_size: int,
        memory_tokens: int,
        layers: int = 2,
        heads: int = 8,
        ffn_multiplier: int = 4,
        adapter_multiplier: int = 2,
        dropout: float = 0.0,
        recurrent: bool = True,
        detach_prev_memory: bool = False,
    ) -> None:
        super().__init__(
            hidden_size=hidden_size,
            memory_tokens=memory_tokens,
            layers=layers,
            heads=heads,
            ffn_multiplier=ffn_multiplier,
            adapter_multiplier=adapter_multiplier,
            dropout=dropout,
            recurrent=recurrent,
            detach_prev_memory=detach_prev_memory,
        )


# Descriptive alias for callers that prefer an explicit component name.
QFormerMemoryCompressor = MaskedQFormer


def _cpu_smoke_test() -> None:
    """Exercise masking, recurrence and metrics on CPU."""
    torch.manual_seed(0)
    evidence = torch.randn(2, 5, 16)
    evidence_mask = torch.tensor(
        [[True, True, True, False, False], [True, False, True, False, False]]
    )
    for model in (MaskedQFormer(16, 3, layers=2, heads=4, detach_prev_memory=True),):
        memory = model(evidence, evidence_mask)
        updated = model(evidence[:, :2], evidence_mask[:, :2], memory)
        assert memory.shape == updated.shape == (2, 3, 16)
        assert torch.isfinite(updated).all()
        print(
            type(model).__name__,
            tuple(updated.shape),
            f"drift={memory_drift(updated, memory).item():.4f}",
            f"cosine={memory_cosine(updated, memory).item():.4f}",
        )


if __name__ == "__main__":
    _cpu_smoke_test()
