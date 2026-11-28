"""Merge the LoRA adapter into the fp16 base model, ready for GGUF conversion.

    ~/aidesk-gpu/venv/bin/python setup/lora/merge.py --adapter var/lora/qwen3-1.7b-support-v2/adapter

Plain transformers + peft (no Unsloth): the base is Qwen/Qwen3-1.7B from Qwen's own organisation in
fp16, the adapter is applied and folded into the weights, and the result is saved as safetensors.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="default: <adapter>/../merged")
    args = ap.parse_args()
    out = args.out or args.adapter.parent / "merged"

    config = json.loads((args.adapter / "adapter_config.json").read_text())
    if config.get("base_model_name_or_path") not in {args.base, None}:
        print(f"note: the adapter was trained on {config['base_model_name_or_path']}, merging into {args.base}")
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float16)
    model = PeftModel.from_pretrained(model, str(args.adapter)).merge_and_unload()
    model.save_pretrained(str(out), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(args.adapter)).save_pretrained(str(out))
    print(json.dumps({"merged": str(out), "base": args.base,
                      "trained_on": config.get("base_model_name_or_path"), "rank": config.get("r")}))


if __name__ == "__main__":
    main()
