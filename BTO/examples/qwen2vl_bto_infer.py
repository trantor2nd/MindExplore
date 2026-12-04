from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bto import Qwen2VLBTOConfig, generate_with_bto, validate_qwen2vl_interface


DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoint-735-merged1"


def inspect_checkpoint(path: Path) -> dict[str, Any]:
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    preprocessor = json.loads((path / "preprocessor_config.json").read_text(encoding="utf-8"))
    index = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    block_ids = []
    for key in index["weight_map"]:
        match = re.match(r"visual\.blocks\.(\d+)\.", key)
        if match:
            block_ids.append(int(match.group(1)))
    return {
        "architecture": config["architectures"][0],
        "model_type": config["model_type"],
        "transformers_version": config.get("transformers_version"),
        "hidden_size": config["hidden_size"],
        "vision_blocks": max(block_ids) + 1,
        "image_token_id": config["image_token_id"],
        "spatial_merge_size": preprocessor["merge_size"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference-only BTO for Qwen2-VL")
    parser.add_argument("--model", default=str(DEFAULT_CHECKPOINT), help="merged Qwen2-VL checkpoint")
    parser.add_argument("--image", help="RGB input; not required with --check-only")
    parser.add_argument("--prompt", default="根据当前图像判断下一步动作。")
    parser.add_argument("--target-tokens", type=int, default=75)
    parser.add_argument("--qk-layer", type=int, default=-2)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--bto",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable BTO (use --no-bto for the untouched Qwen2-VL path)",
    )
    parser.add_argument(
        "--attn-implementation",
        choices=("flash_attention_2", "sdpa", "eager"),
        default="flash_attention_2",
    )
    parser.add_argument("--check-only", action="store_true", help="validate checkpoint files without loading 7B weights")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model).expanduser().resolve()
    profile = inspect_checkpoint(model_path)
    print(f"checkpoint profile: {profile}")
    if profile != {
        "architecture": "Qwen2VLForConditionalGeneration",
        "model_type": "qwen2_vl",
        "transformers_version": "4.45.0",
        "hidden_size": 3584,
        "vision_blocks": 32,
        "image_token_id": 151655,
        "spatial_merge_size": 2,
    }:
        raise SystemExit("checkpoint metadata differs from checkpoint-735-merged1; review the adapter assumptions")
    if args.check_only:
        print("checkpoint interface OK; qk_layer=-2 resolves to visual.blocks.30")
        return
    if not args.image:
        raise SystemExit("--image is required unless --check-only is used")
    try:
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    except ImportError as error:
        raise SystemExit("Install transformers and qwen-vl-utils in the Qwen2-VL inference environment") from error

    if not torch.cuda.is_available():
        raise SystemExit("Qwen2-VL-7B BTO inference requires a CUDA environment")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
        device_map="auto",
    ).eval()
    processor = AutoProcessor.from_pretrained(model_path)
    bto_config = Qwen2VLBTOConfig(target_tokens=args.target_tokens, qk_layer=args.qk_layer)
    if args.bto:
        print(f"BTO enabled; loaded model interface: {validate_qwen2vl_interface(model, bto_config)}")
    else:
        print("BTO disabled; using the untouched Qwen2-VL generate path")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": args.image},
                {"type": "text", "text": args.prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=images,
        videos=videos,
        padding=True,
        return_tensors="pt",
    )
    vision_device = model.visual.get_device() if hasattr(model.visual, "get_device") else next(model.parameters()).device
    inputs = inputs.to(vision_device)
    if args.bto:
        generated, audit = generate_with_bto(
            model,
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            pixel_values=inputs.pixel_values,
            image_grid_thw=inputs.image_grid_thw,
            bto_config=bto_config,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )
        prompt_length = audit.input_ids.shape[1]
        print(
            f"visual tokens: {audit.original_image_tokens} -> "
            f"{[len(item.stage1_indices[0]) for item in audit.bto_outputs]} -> "
            f"{audit.compressed_image_tokens}"
        )
    else:
        generated = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )
        prompt_length = inputs.input_ids.shape[1]
        original_tokens = int((inputs.input_ids == model.config.image_token_id).sum().item())
        print(f"visual tokens: {original_tokens} -> {original_tokens} (BTO bypassed)")
    new_tokens = generated[:, prompt_length:]
    print(processor.batch_decode(new_tokens, skip_special_tokens=True)[0])


if __name__ == "__main__":
    main()
