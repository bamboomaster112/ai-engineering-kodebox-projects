# Lab 08: One planned GPU session (open models, images, fine-tuning)

**Goal:** use one paid GPU session on the AI on GPU KodeBox (Tesla T4, 16 GB, 25 credits an hour, stops
after 30 idle minutes) to do the three things that need a GPU:

1. Run AI Desk on open models (`gpu-local` profile: Qwen3 8B and 4B through Ollama) through the same
   eval gate as the KodeKey profile, with the same KodeKey judge, so the scores compare.
2. Add an image service: SDXL on 127.0.0.1, behind prompt and output checks.
3. Fine-tune a small model (Qwen3-1.7B, QLoRA) on the support bot's answer style, with training data
   written by local Qwen3, and measure it against the base model on articles it never saw.

The rule for the session: the GPU always has one job, and only one. Code was written and tested offline
first (fake worker, fake model) so paid time goes to running it. `setup/gpu-stage.sh` moves the GPU
between jobs (`chat`, `images`, `train`). There is no keep-alive trick; when the work is done, the box is
stopped.

Policy notes: models come from the owners' own organisations (Qwen, Stability AI, CompVis) or the Ollama
library, all listed with licences in `MODELS.md`; every server listens on 127.0.0.1; the image service
refuses sexual content, children, gore, real people and copyrighted characters before and after
generation, and takes no uploads; training data never comes from hosted models.

---

## Step 1: Start the box and set it up

Start `my-ai-server` from the KodeBox dashboard. The image ships the NVIDIA driver, Docker, Ollama (as a
systemd service on 127.0.0.1:11434) and the Hugging Face CLI, but not `uv` or the repo.

```bash
curl -LsSf https://astral.sh/uv/install.sh -o /tmp/uv-install.sh && sh /tmp/uv-install.sh
export PATH="$HOME/.local/bin:$PATH"
git clone https://github.com/bamboomaster112/ai-engineering-kodebox-projects.git
cd ai-engineering-kodebox-projects
OLLAMA_CONTEXT_LENGTH=16384 OLLAMA_MAX_LOADED_MODELS=3 ./setup/install-ollama.sh qwen3:4b qwen3:8b
./setup/bootstrap.sh
```

The judge stays on KodeKey, so the key goes in `~/.env` on this box too (`OPENAI_API_KEY=...`, mode 600).
Without it the gate still runs and reports everything except the two judge scores.

RESULTS_STEP1

## Step 2: The eval gate on open models

```bash
AIDESK_PROFILE=gpu-local uv run pytest -m live tests/evals/test_evals.py -s
```

RESULTS_STEP2

## Step 3: GPU extras

```bash
./setup/install-gpu-extras.sh     # ~/aidesk-gpu/venv: Unsloth (torch, transformers, peft, trl), diffusers
```

RESULTS_STEP3

## Step 4: Training data from local Qwen3

```bash
AIDESK_PROFILE=gpu-local uv run python setup/lora/make_dataset.py
```

The script refuses to run unless the `main` role is served by Ollama: hosted providers' terms forbid
using their outputs to train other models. For each help-center section (the two planted community
articles excluded), Qwen3 8B writes two questions the section answers and one it does not, then a
reference answer in AI Desk's style, with a distractor section from another article as source [2].
Answers that break the style (no citation, a citation to a source that does not exist, or a refusal
that should have been an answer) are dropped. Three articles are held out for evaluation.

RESULTS_STEP4

## Step 5: QLoRA training

```bash
./setup/gpu-stage.sh train                      # unload Ollama's models: the GPU is for training now
~/aidesk-gpu/venv/bin/python setup/lora/train.py
~/aidesk-gpu/venv/bin/python setup/lora/evaluate.py
```

Qwen3-1.7B from Qwen's own organisation, quantized to 4 bit on load, LoRA rank 16 on all attention and MLP
projections, fp16 (the T4 has no bf16), loss on the answers only, checkpoints every 20 steps so a
re-run resumes.

RESULTS_STEP5

## Step 6: The image service

```bash
./setup/gpu-stage.sh images                     # unload Qwen3, start the SDXL worker on 127.0.0.1:8003
~/aidesk-gpu/venv/bin/python setup/pin-image-models.py
```

RESULTS_STEP6

## Step 7: Stop the box

RESULTS_STEP7
