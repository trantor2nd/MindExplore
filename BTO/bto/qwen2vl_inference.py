from __future__ import annotations

import math
import inspect
import types
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
from torch import Tensor, nn

from .core import BTOConfig, BTOOutput, BiviewTokenOptimizer


@dataclass(frozen=True)
class Qwen2VLBTOConfig:
    """Inference-only BTO settings for Qwen2-VL.

    ``qk_layer=-2`` selects the penultimate vision-transformer block.  Q/K
    attention is evaluated in chunks, so FlashAttention can stay enabled for
    the actual vision and language-model forward passes.
    """

    target_tokens: int = 75
    qk_layer: int = -2
    qk_chunk_size: int = 256
    padding_side: str = "left"
    bto: BTOConfig = field(
        default_factory=lambda: BTOConfig(
            alpha=0.7,
            pivot_ratio=0.05,
            similarity_threshold=0.8,
            target_keep_ratio=0.111,
            # Paper Eq. (14): score using all singular components.
            svd_rank=None,
            svd_method="exact",
        )
    )

    def __post_init__(self) -> None:
        if self.target_tokens < 1:
            raise ValueError("target_tokens must be positive")
        if self.qk_chunk_size < 1:
            raise ValueError("qk_chunk_size must be positive")
        if self.padding_side not in {"left", "right"}:
            raise ValueError("padding_side must be 'left' or 'right'")


@dataclass
class CompressedPrefill:
    """Inputs ready for the first language-model generation step."""

    input_ids: Tensor
    inputs_embeds: Tensor
    attention_mask: Tensor
    position_ids: Tensor
    rope_deltas: Tensor
    bto_outputs: list[BTOOutput]
    original_image_tokens: list[int]
    compressed_image_tokens: list[int]


def validate_qwen2vl_interface(
    model: nn.Module, config: Qwen2VLBTOConfig | None = None
) -> dict[str, int | str]:
    """Validate the concrete Qwen2-VL interface before allocating image tensors."""

    config = config or Qwen2VLBTOConfig()
    model_config = getattr(model, "config", None)
    if model_config is None or getattr(model_config, "model_type", None) != "qwen2_vl":
        raise TypeError("BTO expects a Hugging Face Qwen2-VL model")
    if not hasattr(model, "visual") or not hasattr(model, "get_input_embeddings"):
        raise TypeError("model must expose .visual and get_input_embeddings()")
    blocks = getattr(model.visual, "blocks", None)
    if blocks is None or not len(blocks):
        raise TypeError("Qwen2-VL visual encoder must expose .blocks")
    layer_index = config.qk_layer if config.qk_layer >= 0 else len(blocks) + config.qk_layer
    if not 0 <= layer_index < len(blocks):
        raise ValueError(f"qk_layer {config.qk_layer} is invalid for {len(blocks)} vision blocks")
    attention = getattr(blocks[layer_index], "attn", None)
    if attention is None or not hasattr(attention, "qkv"):
        raise TypeError("selected vision block must expose attn.qkv (Transformers 4.45 Qwen2-VL interface)")
    vision_config = model_config.vision_config
    merge_size = int(getattr(vision_config, "spatial_merge_size", 0))
    if merge_size < 1:
        raise ValueError("vision_config.spatial_merge_size is missing")
    return {
        "architecture": model.__class__.__name__,
        "hidden_size": int(model_config.hidden_size),
        "vision_blocks": len(blocks),
        "qk_layer": layer_index,
        "spatial_merge_size": merge_size,
        "image_token_id": int(model_config.image_token_id),
    }


def _rotate_half(x: Tensor) -> Tensor:
    first, second = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-second, first), dim=-1)


def _apply_vision_rope(x: Tensor, rotary: Tensor | None) -> Tensor:
    """Apply the Qwen2-VL vision RoPE to ``[N,H,D]`` Q or K tensors."""

    if rotary is None:
        return x
    rotary = rotary.to(device=x.device, dtype=torch.float32)
    if rotary.ndim == 3 and rotary.shape[0] == 1:
        rotary = rotary.squeeze(0)
    if rotary.ndim != 2:
        raise ValueError(f"unsupported vision rotary shape: {tuple(rotary.shape)}")
    cos = rotary.cos().unsqueeze(1).repeat(1, 1, 2)
    sin = rotary.sin().unsqueeze(1).repeat(1, 1, 2)
    work = x.float()
    return (work * cos + _rotate_half(work) * sin).to(x.dtype)


def mean_received_attention(q: Tensor, k: Tensor, chunk_size: int = 256) -> Tensor:
    """Return Eq. (12)'s received-attention score without materializing HxNxN.

    Args:
        q, k: tensors with shape ``[N,H,D]`` after vision RoPE.
    """

    if q.shape != k.shape or q.ndim != 3:
        raise ValueError("q and k must have the same [N,H,D] shape")
    n_tokens, n_heads, head_dim = q.shape
    qh = q.float().permute(1, 0, 2)
    kh = k.float().permute(1, 0, 2)
    received = torch.zeros(n_tokens, device=q.device, dtype=torch.float32)
    scale = 1.0 / math.sqrt(head_dim)
    for start in range(0, n_tokens, chunk_size):
        logits = torch.matmul(qh[:, start : start + chunk_size], kh.transpose(-1, -2)) * scale
        probabilities = torch.softmax(logits, dim=-1)
        received.add_(probabilities.sum(dim=(0, 1)))
    return received / float(n_heads * n_tokens)


class VisionQKCapture:
    """Capture one Qwen2-VL vision block's Q/K and produce per-image scores."""

    def __init__(self, visual: nn.Module, layer: int = -2, chunk_size: int = 256) -> None:
        blocks = getattr(visual, "blocks", None)
        if blocks is None or len(blocks) == 0:
            raise ValueError("visual encoder does not expose a non-empty .blocks sequence")
        index = layer if layer >= 0 else len(blocks) + layer
        if not 0 <= index < len(blocks):
            raise ValueError(f"qk_layer {layer} is outside a {len(blocks)}-block vision encoder")
        attention = getattr(blocks[index], "attn", None)
        if attention is None or not hasattr(attention, "qkv"):
            raise ValueError("selected vision block does not expose attn.qkv")
        self.attention = attention
        self.layer_index = index
        self.chunk_size = chunk_size
        self.scores: list[Tensor] = []
        self._handle: Any = None

    def __enter__(self) -> "VisionQKCapture":
        try:
            self._handle = self.attention.register_forward_pre_hook(self._hook, with_kwargs=True)
        except TypeError as error:
            raise RuntimeError("this PyTorch version lacks forward hooks with keyword arguments") from error
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    @torch.no_grad()
    def _hook(self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        hidden = args[0] if args else kwargs.get("hidden_states")
        if hidden is None or hidden.ndim != 2:
            raise ValueError("vision attention input must have shape [N,D]")
        cu_seqlens = kwargs.get("cu_seqlens", args[1] if len(args) > 1 else None)
        rotary = kwargs.get(
            "rotary_pos_emb",
            kwargs.get("position_embeddings", args[2] if len(args) > 2 else None),
        )
        if isinstance(rotary, tuple):
            # Newer Transformers may pass (cos, sin). The qkv input is still
            # sufficient for ranking; avoid applying an incompatible format.
            rotary = None

        num_heads = int(getattr(module, "num_heads"))
        qkv = module.qkv(hidden)
        head_dim = qkv.shape[-1] // (3 * num_heads)
        q, k, _ = (
            qkv.reshape(hidden.shape[0], 3, num_heads, head_dim)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        q = _apply_vision_rope(q, rotary)
        k = _apply_vision_rope(k, rotary)

        if cu_seqlens is None:
            boundaries = [0, hidden.shape[0]]
        else:
            boundaries = [int(value) for value in cu_seqlens.detach().cpu().tolist()]
        self.scores = [
            mean_received_attention(q[start:end], k[start:end], self.chunk_size)
            for start, end in zip(boundaries[:-1], boundaries[1:])
        ]


def _vision_output_tensor(output: Any) -> Tensor:
    if isinstance(output, Tensor):
        return output
    pooler_output = getattr(output, "pooler_output", None)
    if isinstance(pooler_output, Tensor):
        return pooler_output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], Tensor):
        return output[0]
    raise TypeError("could not find merged image embeddings in visual encoder output")


def _merged_counts(image_grid_thw: Tensor, merge_size: int) -> list[int]:
    area = merge_size * merge_size
    return [int(row.prod().item()) // area for row in image_grid_thw]


def _aggregate_patch_scores(scores: Sequence[Tensor], merge_size: int) -> list[Tensor]:
    area = merge_size * merge_size
    aggregated: list[Tensor] = []
    for score in scores:
        if score.numel() % area:
            raise ValueError("pre-merger token count is not divisible by spatial_merge_size**2")
        aggregated.append(score.reshape(-1, area).mean(dim=-1))
    return aggregated


def _vision_positions(grid: Tensor, merge_size: int, offset: int) -> Tensor:
    t = int(grid[0].item())
    h = int(grid[1].item()) // merge_size
    w = int(grid[2].item()) // merge_size
    ti = torch.arange(t, device=grid.device).view(-1, 1).expand(-1, h * w).flatten()
    hi = torch.arange(h, device=grid.device).view(1, -1, 1).expand(t, -1, w).flatten()
    wi = torch.arange(w, device=grid.device).view(1, 1, -1).expand(t, h, -1).flatten()
    return torch.stack((ti, hi, wi), dim=0) + offset


def _contiguous_runs(mask: Tensor) -> list[tuple[int, int]]:
    indices = torch.nonzero(mask, as_tuple=False).flatten().tolist()
    if not indices:
        return []
    runs: list[tuple[int, int]] = []
    start = previous = indices[0]
    for index in indices[1:]:
        if index != previous + 1:
            runs.append((start, previous + 1))
            start = index
        previous = index
    runs.append((start, previous + 1))
    return runs


def _pad_sequences(
    ids: list[Tensor], embeds: list[Tensor], positions: list[Tensor], pad_id: int, padding_side: str
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    batch = len(ids)
    max_length = max(sequence.numel() for sequence in ids)
    hidden = embeds[0].shape[-1]
    device, dtype = embeds[0].device, embeds[0].dtype
    padded_ids = torch.full((batch, max_length), pad_id, dtype=ids[0].dtype, device=device)
    padded_embeds = torch.zeros((batch, max_length, hidden), dtype=dtype, device=device)
    mask = torch.zeros((batch, max_length), dtype=torch.long, device=device)
    padded_positions = torch.ones((3, batch, max_length), dtype=torch.long, device=device)
    for batch_index, (seq_ids, seq_embeds, seq_positions) in enumerate(zip(ids, embeds, positions)):
        length = seq_ids.numel()
        start = max_length - length if padding_side == "left" else 0
        stop = start + length
        padded_ids[batch_index, start:stop] = seq_ids
        padded_embeds[batch_index, start:stop] = seq_embeds
        mask[batch_index, start:stop] = 1
        padded_positions[:, batch_index, start:stop] = seq_positions
    return padded_ids, padded_embeds, mask, padded_positions


@torch.inference_mode()
def prepare_qwen2vl_bto_prefill(
    model: nn.Module,
    *,
    input_ids: Tensor,
    pixel_values: Tensor,
    image_grid_thw: Tensor,
    attention_mask: Tensor | None = None,
    config: Qwen2VLBTOConfig | None = None,
) -> CompressedPrefill:
    """Encode images, run BTO, and construct a shorter Qwen2-VL prefill."""

    config = config or Qwen2VLBTOConfig()
    validate_qwen2vl_interface(model, config)
    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape [B,L]")
    if image_grid_thw is None or image_grid_thw.ndim != 2:
        raise ValueError("image_grid_thw must have shape [num_images,3]")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    video_token_id = getattr(model.config, "video_token_id", None)
    if video_token_id is not None and bool((input_ids == int(video_token_id)).any()):
        raise NotImplementedError("the first inference adapter version supports images, not video spans")

    visual = model.visual
    visual_dtype = visual.get_dtype() if hasattr(visual, "get_dtype") else pixel_values.dtype
    with VisionQKCapture(visual, config.qk_layer, config.qk_chunk_size) as capture:
        visual_output = visual(pixel_values.to(dtype=visual_dtype), grid_thw=image_grid_thw)
    image_embeds = _vision_output_tensor(visual_output)

    merge_size = int(model.config.vision_config.spatial_merge_size)
    counts = _merged_counts(image_grid_thw, merge_size)
    if sum(counts) != image_embeds.shape[0]:
        raise ValueError(f"grid describes {sum(counts)} merged tokens, visual encoder returned {image_embeds.shape[0]}")
    attention_scores = _aggregate_patch_scores(capture.scores, merge_size)
    if [score.numel() for score in attention_scores] != counts:
        raise ValueError("Q/K score counts do not match merged image-token counts")

    optimizer = BiviewTokenOptimizer(config.bto).to(image_embeds.device)
    image_groups = list(torch.split(image_embeds, counts, dim=0))
    outputs: list[BTOOutput] = []
    compressed_groups: list[Tensor] = []
    for tokens, scores in zip(image_groups, attention_scores):
        target = min(config.target_tokens, tokens.shape[0])
        output = optimizer(tokens.unsqueeze(0), scores.unsqueeze(0), target_tokens=target)
        outputs.append(output)
        compressed_groups.append(output.compressed_tokens[0])

    token_embedding = model.get_input_embeddings()
    all_text_embeds = token_embedding(input_ids).to(image_embeds.dtype)
    image_token_id = int(model.config.image_token_id)
    pad_id = int(getattr(model.config, "pad_token_id", 0) or 0)

    sequence_ids: list[Tensor] = []
    sequence_embeds: list[Tensor] = []
    sequence_positions: list[Tensor] = []
    global_image = 0
    for batch_index in range(input_ids.shape[0]):
        valid = attention_mask[batch_index].bool()
        ids = input_ids[batch_index, valid]
        embeds = all_text_embeds[batch_index, valid]
        runs = _contiguous_runs(ids == image_token_id)
        pieces_ids: list[Tensor] = []
        pieces_embeds: list[Tensor] = []
        pieces_positions: list[Tensor] = []
        cursor = 0
        position_offset = 0
        for start, end in runs:
            text_length = start - cursor
            if text_length:
                pieces_ids.append(ids[cursor:start])
                pieces_embeds.append(embeds[cursor:start])
                text_pos = torch.arange(text_length, device=ids.device) + position_offset
                pieces_positions.append(text_pos.view(1, -1).expand(3, -1))
                position_offset += text_length

            if global_image >= len(outputs):
                raise ValueError("input_ids contain more image spans than image_grid_thw")
            expected = counts[global_image]
            if end - start != expected:
                raise ValueError(f"image span has {end-start} placeholders, expected {expected}")
            output = outputs[global_image]
            centers = output.center_indices[0]
            compressed = compressed_groups[global_image].to(embeds.device, embeds.dtype)
            original_positions = _vision_positions(image_grid_thw[global_image], merge_size, position_offset)
            pieces_ids.append(ids.new_full((compressed.shape[0],), image_token_id))
            pieces_embeds.append(compressed)
            pieces_positions.append(original_positions[:, centers.to(original_positions.device)].to(ids.device))
            grid = image_grid_thw[global_image]
            position_offset += max(
                int(grid[0].item()),
                int(grid[1].item()) // merge_size,
                int(grid[2].item()) // merge_size,
            )
            global_image += 1
            cursor = end

        if cursor < ids.numel():
            length = ids.numel() - cursor
            pieces_ids.append(ids[cursor:])
            pieces_embeds.append(embeds[cursor:])
            text_pos = torch.arange(length, device=ids.device) + position_offset
            pieces_positions.append(text_pos.view(1, -1).expand(3, -1))
        sequence_ids.append(torch.cat(pieces_ids, dim=0))
        sequence_embeds.append(torch.cat(pieces_embeds, dim=0))
        sequence_positions.append(torch.cat(pieces_positions, dim=1))

    if global_image != len(outputs):
        raise ValueError("image_grid_thw contains images not represented in input_ids")
    packed_ids, packed_embeds, packed_mask, packed_positions = _pad_sequences(
        sequence_ids, sequence_embeds, sequence_positions, pad_id, config.padding_side
    )
    max_positions = packed_positions.masked_fill(~packed_mask.bool().unsqueeze(0), 0).amax(dim=(0, 2))
    rope_deltas = (max_positions + 1 - packed_ids.shape[1]).unsqueeze(1)
    return CompressedPrefill(
        input_ids=packed_ids,
        inputs_embeds=packed_embeds,
        attention_mask=packed_mask,
        position_ids=packed_positions,
        rope_deltas=rope_deltas,
        bto_outputs=outputs,
        original_image_tokens=counts,
        compressed_image_tokens=[group.shape[0] for group in compressed_groups],
    )


@torch.inference_mode()
def generate_with_bto(
    model: nn.Module,
    *,
    input_ids: Tensor,
    pixel_values: Tensor,
    image_grid_thw: Tensor,
    attention_mask: Tensor | None = None,
    bto_config: Qwen2VLBTOConfig | None = None,
    **generation_kwargs: Any,
) -> tuple[Any, CompressedPrefill]:
    """Run Qwen2-VL generation with a compressed visual prefill.

    The returned ``CompressedPrefill`` exposes token counts and BTO mappings for
    auditing. Only Hugging Face/PyTorch generation is supported; vLLM requires a
    separate executor integration.
    """

    prepared = prepare_qwen2vl_bto_prefill(
        model,
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        attention_mask=attention_mask,
        config=bto_config,
    )
    # BTO uses a shortened KV cache; decoding must keep that cache enabled.
    if generation_kwargs.get("use_cache", True) is False:
        raise ValueError("BTO generation requires use_cache=True")
    generation_kwargs["use_cache"] = True
    original_prepare = model.prepare_inputs_for_generation
    forward_parameters = inspect.signature(model.forward).parameters

    compressed_length = prepared.inputs_embeds.shape[1]
    if prepared.input_ids.shape[1] != compressed_length:
        raise RuntimeError(
            "BTO input mismatch: "
            f"input_ids={tuple(prepared.input_ids.shape)}, "
            f"inputs_embeds={tuple(prepared.inputs_embeds.shape)}"
        )
    if prepared.attention_mask.shape[1] != compressed_length:
        raise RuntimeError(
            "BTO mask mismatch: "
            f"attention_mask={tuple(prepared.attention_mask.shape)}, "
            f"inputs_embeds={tuple(prepared.inputs_embeds.shape)}"
        )
    if prepared.position_ids.shape[-1] != compressed_length:
        raise RuntimeError(
            "BTO position mismatch: "
            f"position_ids={tuple(prepared.position_ids.shape)}, "
            f"inputs_embeds={tuple(prepared.inputs_embeds.shape)}"
        )

    compressed_cache_position = torch.arange(
        compressed_length,
        dtype=torch.long,
        device=prepared.inputs_embeds.device,
    )

    def prepare_with_compressed_mrope(
        self,
        input_ids: Tensor,
        past_key_values: Any = None,
        attention_mask: Tensor | None = None,
        inputs_embeds: Tensor | None = None,
        cache_position: Tensor | None = None,
        position_ids: Tensor | None = None,
        use_cache: bool = True,
        pixel_values: Tensor | None = None,
        pixel_values_videos: Tensor | None = None,
        image_grid_thw: Tensor | None = None,
        video_grid_thw: Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        # MODIFIED: use the generation-side cache index, not the forward dict.
        # Transformers 4.45.0 deliberately omits cache_position from that dict.
        if cache_position is None or cache_position.numel() == 0:
            if past_key_values is not None:
                raise RuntimeError("BTO decode requires a valid cache_position")
            cache_position = compressed_cache_position
        is_prefill = int(cache_position[0].item()) == 0

        # Match expanded batches (e.g. beam search) to the original samples.
        batch_size = input_ids.shape[0]
        original_batch = prepared.input_ids.shape[0]
        if batch_size % original_batch:
            raise RuntimeError("BTO generation batch size is incompatible with prefill")
        repeats = batch_size // original_batch
        delta = prepared.rope_deltas.repeat_interleave(repeats, dim=0)
        delta = delta.to(input_ids.device)

        # MODIFIED: supply explicit 3-D M-RoPE positions at every step.
        # Avoid recalculating positions from the already compressed image spans.
        if is_prefill:
            step_positions = prepared.position_ids.repeat_interleave(repeats, dim=1)
            step_positions = step_positions.to(input_ids.device)
        else:
            step_positions = (cache_position.to(input_ids.device).reshape(1, -1) + delta)
            step_positions = step_positions.unsqueeze(0).expand(3, -1, -1)

        kwargs.pop("rope_deltas", None)
        model_inputs = original_prepare(
            input_ids=input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=step_positions,
            use_cache=use_cache,
            pixel_values=None,
            pixel_values_videos=None,
            image_grid_thw=None,
            video_grid_thw=None,
            rope_deltas=delta,
            **kwargs,
        )
        model_inputs["position_ids"] = step_positions

        # MODIFIED: cache_position belongs to generation bookkeeping in 4.45.0,
        # but some newer forward signatures accept it directly.
        if "cache_position" in forward_parameters:
            model_inputs["cache_position"] = cache_position
        else:
            model_inputs.pop("cache_position", None)
        if "rope_deltas" in forward_parameters:
            model_inputs["rope_deltas"] = delta
        else:
            model_inputs.pop("rope_deltas", None)
        return model_inputs

    model.prepare_inputs_for_generation = types.MethodType(prepare_with_compressed_mrope, model)
    try:
        generated = model.generate(
            input_ids=prepared.input_ids,
            inputs_embeds=prepared.inputs_embeds,
            attention_mask=prepared.attention_mask,
            cache_position=compressed_cache_position,
            pixel_values=None,
            image_grid_thw=None,
            **generation_kwargs,
        )
    finally:
        model.prepare_inputs_for_generation = original_prepare
    return generated, prepared
