# Models used by AI Desk

The KodeBox Terms and Fair Usage Policy allow open models for learning when they are used within
their licences, and ban safety-stripped builds. This file lists every model AI Desk uses, where it
runs, and its licence. Only official builds are pulled: from the Ollama library (`ollama pull`) or from
the model owner's own Hugging Face organisation. Run `./setup/models-inventory.sh` on a box to print
the exact digests of what is installed there, and paste them into the table at the end.

## Through KodeKey (hosted, metered)

| Role in the `kodekey` profile | Model | Terms |
|---|---|---|
| fast, judge | claude-haiku-5-5 | Anthropic, through KodeKey. Outputs are not used to train other models. |
| main | claude-sonnet-5-5 | As above |
| reasoning | claude-opus-5-5 | As above |
| playground extras | gpt-5.4-mini, google/gemini-3.5-flash, qwen/qwen3.8-flash, deepseek/deepseek-v4-flash | Each provider's terms, through KodeKey |

Training data for the phase 8 LoRA is generated with local Qwen3, not with KodeKey models, because
hosted providers' terms forbid using their outputs to train competing models.

## Local, through Ollama on 127.0.0.1

| Model | Used for | Box | Licence | Source |
|---|---|---|---|---|
| qwen3-embedding:0.6b | Vectors for hybrid search (both profiles) | AI Engineering, GPU | Apache-2.0 | Ollama library (Qwen) |
| qwen3:0.6b | Checking the local code path on CPU (`cpu-local` profile) | AI Engineering | Apache-2.0 | Ollama library (Qwen) |
| qwen3:4b | fast role, `gpu-local` profile | GPU | Apache-2.0 | Ollama library (Qwen) |
| qwen3:8b | main and reasoning roles, `gpu-local` profile | GPU | Apache-2.0 | Ollama library (Qwen) |

## Planned for the GPU session (phase 8)

| Model | Used for | Licence | Source |
|---|---|---|---|
| stabilityai/stable-diffusion-xl-base-1.0 | Image service (fp16 on the T4) | CreativeML Open RAIL++-M | Hugging Face, stabilityai |
| madebyollin/sdxl-vae-fp16-fix | VAE that does not overflow in fp16 (avoids black images) | MIT | Hugging Face, madebyollin |
| black-forest-labs/FLUX.1-schnell | Optional, only as a 4-bit or 8-bit build | Apache-2.0 | Hugging Face, black-forest-labs |
| Qwen/Qwen3Guard-Gen-0.6B | Candidate local guard classifier | Apache-2.0 | Hugging Face, Qwen |

Content rules that apply whatever the licence allows: no sexual content, no images of real people,
no copyrighted characters, and no photo uploads to the image service (KodeBox policy, Section C).

## Installed digests

Filled in from `./setup/models-inventory.sh`.

| Box | Model | Digest | Size | Pulled |
|---|---|---|---|---|
| my-ai-engineering | qwen3-embedding:0.6b | ac6da0dfba84 | 0.64 GB | 2026-11-28 |
| my-ai-engineering | qwen3:0.6b | 7df6b6e09427 | 0.52 GB | 2026-11-28 |
