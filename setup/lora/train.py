"""QLoRA fine-tune of Qwen3-1.7B on the support-style dataset, with Unsloth, on the T4.

    ~/aidesk-gpu/venv/bin/python setup/lora/train.py

The base model comes from Qwen's own Hugging Face organisation (Apache-2.0) and is quantized to 4 bit
on load. `use_exact_model_name=True` matters: without it Unsloth silently swaps in its own
pre-quantized copy from the unsloth organisation. T4s have no bf16, so training runs in fp16. Checkpoints are written every 20 steps, and a
re-run resumes from the last one, so an interrupted session loses little work.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from unsloth import FastLanguageModel  # Unsloth must be imported before transformers, peft and trl
from unsloth.chat_templates import train_on_responses_only

from datasets import Dataset
from trl import SFTConfig, SFTTrainer

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--data", type=Path, default=REPO / "var" / "lora" / "dataset.jsonl")
    ap.add_argument("--out", type=Path, default=REPO / "var" / "lora" / "qwen3-1.7b-support")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--rank", type=int, default=16)
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    train = [r for r in rows if r["split"] == "train"]
    model, tokenizer = FastLanguageModel.from_pretrained(args.base, max_seq_length=2048, load_in_4bit=True, dtype=None,
        use_exact_model_name=True)
    model = FastLanguageModel.get_peft_model(
        model, r=args.rank, lora_alpha=args.rank, lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=3407)
    texts = [tokenizer.apply_chat_template(r["messages"], tokenize=False, enable_thinking=False) for r in train]
    dataset = Dataset.from_dict({"text": texts})

    ckpt_dir = args.out / "checkpoints"
    config = SFTConfig(
        output_dir=str(ckpt_dir), dataset_text_field="text", max_seq_length=2048,
        per_device_train_batch_size=4, gradient_accumulation_steps=2, num_train_epochs=args.epochs,
        learning_rate=2e-4, warmup_steps=5, lr_scheduler_type="linear", logging_steps=5,
        save_steps=20, save_total_limit=2, fp16=True, bf16=False, optim="adamw_8bit", weight_decay=0.01,
        seed=3407, report_to="none")
    trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=dataset, args=config)
    # Learn only the assistant's answers, not the long sources in the prompt.
    trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                      response_part="<|im_start|>assistant\n")
    resume = ckpt_dir.exists() and any(ckpt_dir.glob("checkpoint-*"))
    started = time.time()
    stats = trainer.train(resume_from_checkpoint=resume)
    adapter = args.out / "adapter"
    model.save_pretrained(str(adapter))
    tokenizer.save_pretrained(str(adapter))
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    report = {"base": args.base, "examples": len(train), "epochs": args.epochs, "rank": args.rank,
              "steps": trainer.state.global_step, "seconds": round(time.time() - started),
              "first_loss": losses[0] if losses else None, "last_loss": losses[-1] if losses else None,
              "train_runtime": stats.metrics.get("train_runtime"), "adapter": str(adapter), "resumed": resume}
    (args.out / "train-report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
