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
| qwen3:8b | main and reasoning roles, `gpu-local` and `gpu-mixed` profiles | GPU | Apache-2.0 | Ollama library (Qwen) |
| qwen3:1.7b | Baseline for the fine-tuned model and the serving benchmark | GPU | Apache-2.0 | Ollama library (Qwen) |
| aidesk-support:1.7b | AI Desk's fine-tuned Qwen3-1.7B (LoRA v2 merged, GGUF q8_0), built here by `setup/lora/export-ollama.sh` | GPU | Apache-2.0 (Qwen3-1.7B) | This repo, from Qwen/Qwen3-1.7B |

## From Hugging Face (phases 8 and 9)

| Model | Used for | Licence | Source and pinned commit |
|---|---|---|---|
| stabilityai/stable-diffusion-xl-base-1.0 | Image service (fp16 on the T4) | CreativeML Open RAIL++-M | stabilityai, `462165984030` |
| madebyollin/sdxl-vae-fp16-fix | VAE that does not overflow in fp16 (avoids black images) | MIT | madebyollin, `207b116dae70` |
| CompVis/stable-diffusion-safety-checker | Output check on every generated image | Not stated on the model card (used only to block images, as diffusers does by default) | CompVis, `697f152c6b61` |
| Qwen/Qwen3-1.7B | Base model for the QLoRA adapter (4-bit on load); served in fp16 by vLLM on k3s with the adapter (phase 9) | Apache-2.0 | Qwen (lab 08's v1 run used Unsloth's pre-quantized copy by mistake; v2 uses Qwen's own) |
| Qwen/Qwen3Guard-Gen-0.6B | Optional safety model, AI Engineering box (CPU) | Apache-2.0 | Qwen, `fada3b2f655b` (`config/guard-models.json`) |
| Qwen/Qwen3Guard-Gen-4B | Safety model test on the GPU (lab 09), then removed from the cache | Apache-2.0 | Qwen |

Full commits are in `config/image-models.json` and `config/guard-models.json`; `setup/pin-image-models.py`
records them after the first download. The SDXL, VAE and checker weights were removed from the GPU box's
cache in lab 09 to make room for the vLLM image; the image worker downloads the same pinned commits again
on its next start. Not used: black-forest-labs/FLUX.1-schnell (Apache-2.0, only as a 4-bit or 8-bit build).

## Serving images (phase 9, on k3s)

| Image | Version | Source |
|---|---|---|
| vLLM OpenAI server | `docker.io/vllm/vllm-openai:v0.26.0` (8.9 GB) | vLLM project, as pinned by llm-d v0.9.0 |
| llm-d router (Endpoint Picker + Envoy) | chart `oci://ghcr.io/llm-d/charts/llm-d-router-standalone` v0.10.0 | llm-d (CNCF sandbox) |
| llm-d vLLM simulator (CPU dry run) | `ghcr.io/llm-d/llm-d-inference-sim:v0.10.2` | llm-d |
| NVIDIA device plugin | Helm chart 0.19.2 | NVIDIA |

Content rules that apply whatever the licence allows: no sexual content, no images of real people,
no copyrighted characters, and no photo uploads to the image service (KodeBox policy, Section C).

## Installed digests

Filled in from `./setup/models-inventory.sh`.

| Box | Model | Digest | Size | Pulled |
|---|---|---|---|---|
| my-ai-engineering | qwen3-embedding:0.6b | ac6da0dfba84 | 0.64 GB | 2026-11-28 |
| my-ai-engineering | qwen3:0.6b | 7df6b6e09427 | 0.52 GB | 2026-11-28 |
| my-ai-server | qwen3-embedding:0.6b | ac6da0dfba84 | 0.64 GB | 2026-11-28 |
| my-ai-server | qwen3:8b | 500a1f067a9f | 5.23 GB | 2026-11-28 |
| my-ai-server | qwen3:4b | 359d7dd4bcda | 2.50 GB | 2026-11-28 |
| my-ai-server | aidesk-support:1.7b | 6b8331f1a172 | 1.8 GB | 2026-11-28 |
