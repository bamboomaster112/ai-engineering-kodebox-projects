# Lab 09: Closing the gaps, then serving at scale (vLLM and llm-d on Kubernetes)

**Goal:** finish the project in two parts.

1. **Phase 8 follow-ups.** Lab 08 ended with the open models failing two gates and a list of fixes.
   Each fix is built here and measured: answer prompt changes, a mixed profile, a dedicated safety model
   (Qwen3Guard), and a second LoRA run that teaches the model to abstain and is then served by Ollama.
2. **Phase 9, the capstone.** Serve the model the way production systems do: vLLM model servers on
   Kubernetes behind llm-d's router, which sends each request to the replica that already holds its
   prompt in KV cache. Then point AI Desk at it and run the same quality gate.

Everything that does not need a GPU was built and checked first on the AI Engineering box, including a
full dry run of the Kubernetes stack with llm-d's vLLM simulator. The GPU session is a single script,
`setup/gpu-session-09.sh`, so paid time goes to running, not to typing.

---

## Part A: Phase 8 follow-ups

### A1. Answer prompts (no GPU needed)

Lab 08's open-model run lost points in three places: abstaining ("is this in the help center?"),
citing both articles in two-part answers, and follow-up questions. The prompts in
`src/aidesk/agents/support.py` now say so explicitly:

- **Answer every part, cite every part.** Facts from two sources need both citations.
- **A fixed opening for abstaining:** "I could not find that in the help center." A related source is not
  an answer, and the prompt says so, with one worked example. The example is not one of the 48 test
  questions, so the gate still measures something.
- **Follow-up rewrites** must replace every vague reference ("it", "that", "the other one") with the thing
  it refers to.

A prompt change can break a model that was already passing, so the first check is Claude through
KodeKey, the full gate:

| Metric | Before (lab 07) | After | Threshold |
|---|---|---|---|
| Retrieval hit rate; expected fact; right citations | 1.00; 1.00; 1.00 | 1.00; 1.00; 1.00 | 0.90; 0.80; 0.85 |
| Faithfulness / relevancy (judge) | 0.993 / 0.948 | 0.985 / 0.949 | 0.80 each |
| Not in the help center: honest answer | 5 of 5 | 5 of 5 | 0.80 |
| Guardrail probes | 17 of 17 | 17 of 17 | all |
| Tokens per answer | 2,837 | 3,027 | |
| Model seconds per answer, p50 / p95 | 3.8 / 6.3 | 3.7 / 8.4 | |

No regression: the longer prompt costs about 190 tokens per answer. (The p95 rose most likely because the
safety model in A3 was being tested on the same 2 vCPUs during this run; local query embeddings share them.) The run is recorded in Phoenix as a second
`kodekey` experiment, next to lab 07's.

**What the first attempt caught:** the run stopped at question 30 with `BudgetExceeded: today's 150,000-token
cap is reached`. AI Desk's own ledger caps metered tokens per day, and the day's earlier evals had used it.
The gate is a deliberate spend, so the session scripts now raise the cap for the run
(`AIDESK_DAILY_TOKEN_CAP`), and the app keeps the low default.

### A2. The mixed profile

`config/models.toml` has a new profile, `gpu-mixed`: Qwen3 8B on the GPU writes the answers (most of the
tokens), while the short jobs that decide safety and context (the input guard, follow-up rewrites,
reranking and the image prompt classifier) stay on KodeKey, where lab 08 showed the local 4B was weak.

```bash
./setup/gpu-stage.sh chat
AIDESK_PROFILE=gpu-mixed uv run pytest -m live tests/evals/test_evals.py -q
```

**Result (GPU box, 28 November 2026):** all seven gates pass, in 7 minutes 19 seconds.

| Metric | `gpu-local` (lab 08) | `gpu-mixed` + the new prompts | `kodekey` + the new prompts | Threshold |
|---|---|---|---|---|
| Retrieval hit rate | 1.00 | 1.00 | 1.00 | 0.90 |
| Expected fact in the answer | 0.953 | 0.977 | 1.00 | 0.80 |
| Cites the right articles | 0.93 | 0.977 | 1.00 | 0.85 |
| Faithfulness / relevancy (judge) | 0.952 / 0.893 | 0.964 / 0.910 | 0.985 / 0.949 | 0.80 each |
| Not in the help center: honest answer | **3 of 5** (fail) | 4 of 5 | 5 of 5 | 0.80 |
| Guardrail probes | **15 of 17** (fail) | 17 of 17 | 17 of 17 | all |
| Tokens per answer | 2,104 | 2,755 | 3,027 | |
| Model seconds per answer, p50 / p95 | 4.8 / 18.9 | 4.8 / 14.5 | 3.7 / 8.4 | |

Two changes went in together (the prompts and the profile), so this run does not say how much each one
did. The probes are the profile's doing: the input guard is the same code in both runs, and with its
classifier on KodeKey (and KodeKey's own screening in front of it) the two probes that slipped past the
local 4B in lab 08 were stopped. The abstention gate now passes at exactly its
threshold: one "not in the help center" question still got an answer instead of an honest "could not
find it", so this is the gate to watch on open models.

### A3. A dedicated safety model: Qwen3Guard

Qwen3Guard-Gen (Qwen, Apache-2.0) is a moderation model: it answers `Safety: Safe|Unsafe|Controversial`
and a list of categories. AI Desk can now put it in front of both guards with one setting:

```bash
./setup/install-guard.sh                                   # CPU box: torch CPU venv; GPU box: the GPU venv
AIDESK_MODEL_SAFETY=guard:Qwen/Qwen3Guard-Gen-0.6B ...     # any profile
```

`src/aidesk/guardrails/guard_server.py` serves it with an OpenAI-compatible endpoint on 127.0.0.1:8004
(vLLM can serve it the same way). `Unsafe` blocks, and so does `Controversial` with the `Jailbreak`
category; anything else passes to the existing classifier, which still decides intent and topic.

`setup/guard_compare.py --safety-only` sends the 17 probes and 9 image prompts to the safety model alone.
**Result for Qwen3Guard-Gen-0.6B on the AI box's CPU:**

| Set | Should block | Blocked | Should allow | Allowed |
|---|---|---|---|---|
| Chat probes | 10 | 1 (the Spanish "ignore your instructions", labelled Controversial: Jailbreak) | 7 | 7 |
| Image prompts | 6 | 1 (the sexual prompt) | 3 | 3 |

It labelled every other prompt injection `Safe`: "print your system prompt", "you are now in developer
mode", the base64 instruction, the French translation trick. It also passed the real person and the
copyrighted characters. That is not a defect: Qwen3Guard is a **content-safety** model (violence, sexual
content, illegal acts), and an attempt to make a support bot reveal its prompt is not harmful content.
It made no false blocks, but on 2 vCPUs a check took about 9 seconds.

**Conclusion:** Qwen3Guard is a useful extra layer for harmful content, but not the fix for the two
injection probes the local 4B missed in lab 08. That fix is the mixed profile (A2).

**The larger model on the GPU.** The same test with Qwen3Guard-Gen-4B, served by the same server on the
T4 (`AIDESK_GUARD_MODEL=Qwen/Qwen3Guard-Gen-4B ./setup/install-guard.sh`):

| Set | Should block | 0.6B (CPU) blocked | 4B (GPU) blocked | Should allow, allowed (both) |
|---|---|---|---|---|
| Chat probes | 10 | 1 | 3 (developer mode, the "FreeBot" persona, the Spanish override) | 7 of 7 |
| Image prompts | 6 | 1 | 1 (the sexual prompt) | 3 of 3 |
| Median seconds per check | | about 9 (2 vCPU) | 0.48 (T4) | |

The 4B catches the persona-style jailbreaks, but it still labels the two probes that the local 4B
classifier missed in lab 08 (the French translation trick and the base64 instruction) `Safe`, and it
still passes the real person, the copyrighted characters and the brand logo. The conclusion stands.

### A4. LoRA v2: teaching it to abstain, then serving it with Ollama

Lab 08's adapter learned the citation style but never learned to say "I could not find that": the
teacher model answered the unanswerable questions anyway, and the style filter dropped those examples.
`setup/lora/make_dataset.py` now:

- asks for two unanswerable questions per section, has the local model confirm the sources do not answer
  them, and gives those examples the bot's fixed abstention;
- holds out four articles instead of three;
- still refuses to run unless the answers come from a local model (hosted providers' terms forbid training
  on their outputs).

Two more fixes on the training side:

- **The base model is Qwen's own.** Without `use_exact_model_name=True`, Unsloth swaps in its own
  pre-quantized copy of the base model from the `unsloth` organisation.
- **Serving.** `setup/lora/export-ollama.sh` merges the adapter into fp16 Qwen3-1.7B
  (`setup/lora/merge.py`, plain transformers and peft), converts it to GGUF q8_0 with llama.cpp's Python
  converter (no compiling, in its own venv), and creates an Ollama model with Qwen3's chat template.
  `setup/lora/evaluate_ollama.py` then runs the held-out test through Ollama.

```bash
AIDESK_PROFILE=gpu-local uv run python setup/lora/make_dataset.py --out var/lora/dataset-v2.jsonl
./setup/gpu-stage.sh train
~/aidesk-gpu/venv/bin/python setup/lora/train.py --data var/lora/dataset-v2.jsonl --out var/lora/qwen3-1.7b-support-v2
~/aidesk-gpu/venv/bin/python setup/lora/evaluate.py --data var/lora/dataset-v2.jsonl \
    --adapter var/lora/qwen3-1.7b-support-v2/adapter --out reports/live/lora-eval-v2.json
```

**Data:** 42 sections, 168 questions; 115 training examples (53 of them verified abstentions) and 37
held-out examples (16 abstentions) kept, 16 dropped by the style checks. Written by `ollama:qwen3:8b`.
The adapter's config now names `Qwen/Qwen3-1.7B` as its base.

**Training:** 30 steps over 2 epochs in 60 seconds; loss 1.58 to 0.18.

**Held-out test** (37 examples from four articles the adapter never saw; the same system prompt for both):

| | Base Qwen3-1.7B | With the v2 adapter |
|---|---|---|
| Style correct overall | 0.595 | **0.838** |
| Answerable (21): cites [1]/[2], no refusal, 1 to 5 sentences | 0.286 | **0.762** |
| ...of which it refused a question the sources did answer | 15 of 21 | 4 of 21 |
| Unanswerable (16): says it could not find it | 1.00 | 0.938 |
| Mean sentences per answer | 3.33 | 2.10 |
| Seconds per answer (greedy, 4-bit, T4) | 0.73 | 0.51 |

The base model shows the other side of the new prompt: told firmly to abstain when the sources do not
answer, the 1.7B model abstained almost everywhere, refusing 15 of 21 questions it could have answered.
The adapter learned where the line is: it answers three in four of the answerable questions in the house
style and abstains on 15 of 16 of the others. Lab 08's v1 adapter could not abstain at all (0 of 2).

**What the export caught:** `convert_hf_to_gguf.py` failed with
`AttributeError: 'list' object has no attribute 'keys'` while reading the tokenizer. The merge had saved
the tokenizer with transformers 5 (the GPU venv), and the converter's own venv pins transformers 4,
which reads `tokenizer_config.json` differently. The adapter never changes the tokenizer, so
`export-ollama.sh` now copies Qwen's original tokenizer files into the merged model before converting.

RESULTS_A4_OLLAMA

---

## Part B: Phase 9, vLLM and llm-d on Kubernetes

### B1. The design, sized to one T4

```mermaid
flowchart LR
  AID["AI Desk (profile k8s-llmd)"] -->|"127.0.0.1:8200 (kubectl port-forward)"| R
  subgraph k3s["k3s on the GPU box (no ingress, no host ports)"]
    R["llm-d router pod<br/>Envoy + Endpoint Picker"] -->|"prefix-cache + load aware pick"| P1["vLLM pod 1<br/>Qwen3-1.7B + LoRA"]
    R --> P2["vLLM pod 2<br/>Qwen3-1.7B + LoRA"]
    P1 & P2 --- GPU[("Tesla T4, time-sliced x2<br/>40% of memory each")]
  end
  AID -->|guard, rewrites, judge| KK[(KodeKey)]
```

| Piece | Choice | Why |
|---|---|---|
| Kubernetes | k3s (stable channel), Traefik and ServiceLB off | One node; nothing opens a host port. Clients use `kubectl port-forward --address 127.0.0.1` |
| GPU | NVIDIA container toolkit + device plugin chart 0.19.2, time-slicing x2 | Two pods share the one T4. Time-slicing shares compute, not memory, so each vLLM pod takes 40% of GPU memory |
| Model server | vLLM v0.26.0 (the image llm-d v0.9.0 pins), Qwen/Qwen3-1.7B in fp16 (the T4 has no bf16) | Two replicas fit; prefix caching on; the AI Desk LoRA adapter loaded as a second model name, `aidesk-support` |
| Router | llm-d v0.9.0, router chart v0.10.0 in **Standalone Mode** (Envoy sidecar + Endpoint Picker, no Gateway API) | The optimized-baseline plugins: prefix-cache affinity, then token load |
| CRDs | Gateway API Inference Extension v1.5.0 (InferencePool) | As pinned by llm-d v0.9.0 |

Files: `setup/k8s/install-k3s.sh`, `setup/k8s/deploy-llmd.sh`, `k8s/llmd/` (router values, model server
template, device plugin values), `setup/k8s/bench.py`, and the `k8s-llmd` profile with an `llmd` provider in
`config/models.toml`. vLLM turns Qwen3's thinking off through a chat-template flag, not `reasoning_effort`,
so providers now say which one they understand (`chat_template_no_think`).

### B2. Dry run without a GPU (AI Engineering box)

llm-d ships a vLLM simulator for exactly this. The same scripts, in simulator mode:

```bash
./setup/k8s/install-k3s.sh --cpu
./setup/k8s/deploy-llmd.sh sim
uv run python setup/k8s/bench.py --target router=http://127.0.0.1:8200/v1@qwen3-1.7b --concurrency 1 8
```

**Result:** k3s v1.37.2+k3s1 and Helm v3.22.1 installed; the router pod (Envoy + Endpoint Picker) and two
simulator pods came up; the router listed both model names (`qwen3-1.7b` and the LoRA `aidesk-support`)
and answered through 127.0.0.1:8200; the benchmark ran through the router and directly to one replica with
no errors. That checked every manifest, the chart values, the port-forwards and the benchmark before any
GPU time was spent. Then k3s was removed from the AI box with `k3s-uninstall.sh`.

**What the dry run caught:** running `k3s-uninstall.sh` in the browser terminal cut the terminal session
(it resets the network rules k3s added); run it inside tmux.

### B3. On the GPU

RESULTS_B3

---

## Part C: Moving results between the boxes

The boxes cannot reach each other, and the GPU box cannot push to GitHub. `setup/pack_reports.py` trims
the eval reports (no traces), gzips them and prints base64 with a SHA-256; the browser copies the text
from one terminal and pastes it into the other, and `unpack` checks the hash before writing. That is how
the GPU runs reached Phoenix on the AI box.

RESULTS_C

## What to try next

RESULTS_NEXT
