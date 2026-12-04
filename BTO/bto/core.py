from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn


ScoreNormalization = Literal["minmax", "zscore", "none"]


@dataclass(frozen=True)
class BTOConfig:
    """Configuration of the two-stage BTO compressor.

    ``target_keep_ratio`` is the fraction that remains after both stages. For
    example, 0.111 corresponds to an 88.9% token reduction ratio.
    """

    alpha: float = 0.5
    pivot_ratio: float = 0.05
    similarity_threshold: float = 0.95
    target_keep_ratio: float = 1.0 / 3.0
    svd_rank: int | None = None
    score_normalization: ScoreNormalization = "minmax"
    eps: float = 1e-6
    # Exact paper scoring by default; randomized approximation is opt-in.
    svd_method: Literal["exact", "lowrank"] = "exact"
    svd_niter: int = 2
    svd_oversample: int = 8

    def __post_init__(self) -> None:
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if not 0.0 < self.pivot_ratio <= 1.0:
            raise ValueError("pivot_ratio must be in (0, 1]")
        if not -1.0 <= self.similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in [-1, 1]")
        if not 0.0 < self.target_keep_ratio <= 1.0:
            raise ValueError("target_keep_ratio must be in (0, 1]")
        if self.svd_rank is not None and self.svd_rank < 1:
            raise ValueError("svd_rank must be positive or None")
        if self.svd_method not in {"exact", "lowrank"}:
            raise ValueError("svd_method must be exact or lowrank")
        if self.svd_method == "lowrank" and self.svd_rank is None:
            raise ValueError("lowrank requires an explicit svd_rank")
        if self.svd_niter < 0 or self.svd_oversample < 0:
            raise ValueError("SVD iteration and oversampling counts must be nonnegative")


@dataclass
class BTOOutput:
    """Outputs and audit information for a BTO forward pass.

    All token indices refer to positions in the original visual-token sequence.
    ``assignments[b][i]`` is the local Stage-2 center id assigned to
    ``stage1_indices[b][i]``.
    """

    compressed_tokens: Tensor
    attention_scores: Tensor
    svd_scores: Tensor
    combined_scores: Tensor
    pivot_indices: list[Tensor]
    stage1_indices: list[Tensor]
    center_indices: Tensor
    assignments: list[Tensor]
    compressed_sizes: Tensor
    source_map: Tensor


class BiviewTokenOptimizer(nn.Module):
    """Training-free two-stage Biview Token Optimization.

    Stage 1 implements Eqs. (12)-(17): attention/SVD pivot scoring followed by
    pivot-guided cosine-similarity pruning. Stage 2 implements Eqs. (18)-(19):
    high-attention centers are retained and low-attention tokens are mean-merged
    into their most similar center.

    The module operates only on visual tokens. Text and special tokens should be
    separated before calling it and concatenated back by the model adapter.
    """

    def __init__(self, config: BTOConfig | None = None) -> None:
        super().__init__()
        self.config = config or BTOConfig()

    def forward(
        self,
        tokens: Tensor,
        attention: Tensor,
        *,
        target_tokens: int | None = None,
        token_sizes: Tensor | None = None,
    ) -> BTOOutput:
        tokens = self._as_batched_tokens(tokens)
        batch, num_tokens, _ = tokens.shape
        target = self._resolve_target(num_tokens, target_tokens)

        attention_scores = self.attention_score(attention, batch, num_tokens).to(
            device=tokens.device, dtype=torch.float32
        )
        svd_scores = self.svd_information_score(tokens)
        normalized_attention = self._normalize_scores(attention_scores)
        normalized_svd = self._normalize_scores(svd_scores)
        combined_scores = (
            self.config.alpha * normalized_attention
            + (1.0 - self.config.alpha) * normalized_svd
        )

        pivot_indices, stage1_indices = self.stage1(
            tokens=tokens,
            combined_scores=combined_scores,
            target_tokens=target,
        )
        compressed, center_indices, assignments, compressed_sizes, source_map = self.stage2(
            tokens=tokens,
            attention_scores=normalized_attention,
            stage1_indices=stage1_indices,
            target_tokens=target,
            token_sizes=token_sizes,
        )
        return BTOOutput(
            compressed_tokens=compressed,
            attention_scores=attention_scores,
            svd_scores=svd_scores,
            combined_scores=combined_scores,
            pivot_indices=pivot_indices,
            stage1_indices=stage1_indices,
            center_indices=center_indices,
            assignments=assignments,
            compressed_sizes=compressed_sizes,
            source_map=source_map,
        )

    def attention_score(self, attention: Tensor, batch: int, num_tokens: int) -> Tensor:
        """Compute mean received attention, matching Eq. (12).

        Accepted shapes: ``[B,H,N,N]``, ``[B,N,N]``, ``[H,N,N]`` for a
        single sample, ``[N,N]``, or precomputed scores ``[B,N]``/``[N]``.
        """
        if not isinstance(attention, Tensor):
            attention = torch.as_tensor(attention)

        if attention.ndim == 1:
            if batch != 1 or attention.shape[0] != num_tokens:
                raise ValueError("1D attention scores require one sample and shape [N]")
            return attention.unsqueeze(0)

        if attention.ndim == 2:
            if attention.shape == (num_tokens, num_tokens):
                if batch != 1:
                    raise ValueError("[N,N] attention is valid only for one sample")
                return attention.mean(dim=0, keepdim=True)
            if attention.shape == (batch, num_tokens):
                return attention
            raise ValueError("2D attention must be [N,N] or [B,N]")

        if attention.ndim == 3:
            if attention.shape[-2:] != (num_tokens, num_tokens):
                raise ValueError("attention matrix dimensions must end with [N,N]")
            if attention.shape[0] == batch:
                return attention.mean(dim=1)
            if batch == 1:
                return attention.mean(dim=(0, 1), keepdim=False).unsqueeze(0)
            raise ValueError("3D attention must be [B,N,N] or [H,N,N] for B=1")

        if attention.ndim == 4:
            if attention.shape[0] != batch or attention.shape[-2:] != (num_tokens, num_tokens):
                raise ValueError("4D attention must have shape [B,H,N,N]")
            return attention.mean(dim=(1, 2))

        raise ValueError("unsupported attention rank")

    def svd_information_score(self, tokens: Tensor) -> Tensor:
        """Eq. (14): sum of absolute singular-component coefficients per token.

        exact + rank=None: all singular components (paper default).
        exact + rank=k: exact decomposition, then top-k scoring (legacy mode).
        lowrank + rank=k: randomized approximation of the top-k components.
        """
        work = tokens.float()
        full_rank = min(work.shape[-2:])
        rank = min(self.config.svd_rank or full_rank, full_rank)
        q = min(full_rank, rank + self.config.svd_oversample)
        if self.config.svd_method == "lowrank" and q < full_rank:
            u, singular_values, _ = torch.svd_lowrank(
                work, q=q, niter=self.config.svd_niter
            )
        else:
            u, singular_values, _ = torch.linalg.svd(work, full_matrices=False)
        return (u[..., :rank] * singular_values[..., None, :rank]).abs().sum(dim=-1)

    def stage1(
        self,
        *,
        tokens: Tensor,
        combined_scores: Tensor,
        target_tokens: int,
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Pivot-guided diversity-preserving pruning from Eqs. (15)-(17)."""
        batch, num_tokens, _ = tokens.shape
        pivot_count = max(1, int(num_tokens * self.config.pivot_ratio))
        pivot_count = min(pivot_count, num_tokens)
        normalized_tokens = F.normalize(tokens.float(), dim=-1, eps=self.config.eps)

        all_pivots: list[Tensor] = []
        all_retained: list[Tensor] = []
        for b in range(batch):
            pivots = torch.topk(combined_scores[b], k=pivot_count, largest=True).indices
            pivot_vectors = normalized_tokens[b, pivots]
            similarity = normalized_tokens[b] @ pivot_vectors.transpose(0, 1)
            max_similarity = similarity.max(dim=-1).values

            retained_mask = max_similarity <= self.config.similarity_threshold
            retained_mask[pivots] = True

            # Stage 2 cannot reconstruct deleted tokens. If epsilon is too
            # aggressive, restore the least-redundant tokens until K remain.
            deficit = target_tokens - int(retained_mask.sum().item())
            if deficit > 0:
                candidates = torch.nonzero(~retained_mask, as_tuple=False).flatten()
                restored = candidates[
                    torch.topk(max_similarity[candidates], k=deficit, largest=False).indices
                ]
                retained_mask[restored] = True

            retained = torch.nonzero(retained_mask, as_tuple=False).flatten().sort().values
            all_pivots.append(pivots.sort().values)
            all_retained.append(retained)
        return all_pivots, all_retained

    def stage2(
        self,
        *,
        tokens: Tensor,
        attention_scores: Tensor,
        stage1_indices: list[Tensor],
        target_tokens: int,
        token_sizes: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, list[Tensor], Tensor, Tensor]:
        """Task-relevant token merging from Eqs. (18)-(19).

        ``token_sizes`` follows ToMe's proportional-attention bookkeeping. With
        the default unit sizes this is exactly the simple mean in BTO Eq. (19).
        Passing accumulated sizes makes repeated compression a weighted mean.
        """
        compressed_batch: list[Tensor] = []
        center_indices_batch: list[Tensor] = []
        all_assignments: list[Tensor] = []
        compressed_sizes_batch: list[Tensor] = []
        source_maps: list[Tensor] = []

        if token_sizes is None:
            token_sizes = torch.ones(
                (*tokens.shape[:2], 1), dtype=tokens.dtype, device=tokens.device
            )
        else:
            token_sizes = torch.as_tensor(token_sizes, device=tokens.device, dtype=tokens.dtype)
            if token_sizes.ndim == 2:
                token_sizes = token_sizes.unsqueeze(-1)
            if token_sizes.shape != (*tokens.shape[:2], 1):
                raise ValueError("token_sizes must have shape [B,N] or [B,N,1]")

        for b, retained_indices in enumerate(stage1_indices):
            retained_tokens = tokens[b, retained_indices]
            retained_sizes = token_sizes[b, retained_indices]
            retained_attention = attention_scores[b, retained_indices]
            keep = min(target_tokens, retained_tokens.shape[0])

            center_positions = torch.topk(retained_attention, k=keep, largest=True).indices
            # Preserve original visual sequence order for position-aware models.
            order = torch.argsort(retained_indices[center_positions])
            center_positions = center_positions[order]
            center_original_indices = retained_indices[center_positions]
            centers = retained_tokens[center_positions]
            center_sizes = retained_sizes[center_positions]

            is_center = torch.zeros(retained_tokens.shape[0], dtype=torch.bool, device=tokens.device)
            is_center[center_positions] = True
            low_positions = torch.nonzero(~is_center, as_tuple=False).flatten()

            assignments = torch.empty(
                retained_tokens.shape[0], dtype=torch.long, device=tokens.device
            )
            assignments[center_positions] = torch.arange(keep, device=tokens.device)

            sums = centers * center_sizes
            size_sums = center_sizes.clone()
            if low_positions.numel() > 0:
                low_tokens = retained_tokens[low_positions]
                low_sizes = retained_sizes[low_positions]
                similarity = F.normalize(low_tokens.float(), dim=-1, eps=self.config.eps) @ F.normalize(
                    centers.float(), dim=-1, eps=self.config.eps
                ).transpose(0, 1)
                low_assignments = similarity.argmax(dim=-1)
                assignments[low_positions] = low_assignments
                sums.index_add_(0, low_assignments, low_tokens * low_sizes)
                size_sums.index_add_(0, low_assignments, low_sizes)

            source = torch.zeros(
                (keep, tokens.shape[1]), dtype=torch.bool, device=tokens.device
            )
            source[assignments, retained_indices] = True

            compressed_batch.append(sums / size_sums.clamp_min(self.config.eps))
            center_indices_batch.append(center_original_indices)
            all_assignments.append(assignments)
            compressed_sizes_batch.append(size_sums)
            source_maps.append(source)

        return (
            torch.stack(compressed_batch, dim=0),
            torch.stack(center_indices_batch, dim=0),
            all_assignments,
            torch.stack(compressed_sizes_batch, dim=0),
            torch.stack(source_maps, dim=0),
        )

    def _normalize_scores(self, scores: Tensor) -> Tensor:
        mode = self.config.score_normalization
        if mode == "none":
            return scores
        if mode == "minmax":
            minimum = scores.amin(dim=-1, keepdim=True)
            maximum = scores.amax(dim=-1, keepdim=True)
            return (scores - minimum) / (maximum - minimum).clamp_min(self.config.eps)
        if mode == "zscore":
            mean = scores.mean(dim=-1, keepdim=True)
            std = scores.std(dim=-1, keepdim=True, unbiased=False).clamp_min(self.config.eps)
            return torch.sigmoid((scores - mean) / std)
        raise ValueError(f"unsupported score normalization: {mode}")

    @staticmethod
    def _as_batched_tokens(tokens: Tensor) -> Tensor:
        if not isinstance(tokens, Tensor):
            tokens = torch.as_tensor(tokens)
        if tokens.ndim == 2:
            tokens = tokens.unsqueeze(0)
        if tokens.ndim != 3:
            raise ValueError("tokens must have shape [N,D] or [B,N,D]")
        if not torch.is_floating_point(tokens):
            tokens = tokens.float()
        return tokens

    def _resolve_target(self, num_tokens: int, target_tokens: int | None) -> int:
        if target_tokens is None:
            target_tokens = int(round(num_tokens * self.config.target_keep_ratio))
        if not 1 <= target_tokens <= num_tokens:
            raise ValueError(f"target_tokens must be in [1, {num_tokens}]")
        return target_tokens

