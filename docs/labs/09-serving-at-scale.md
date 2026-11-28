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
safety model in A3 was being tested on the same 2 vCPUs during this run; local query embeddings share
them.) The run is recorded in Phoenix as a new `kodekey` experiment, next to lab 07's.

**What the first attempt caught:** the run stopped with `BudgetExceeded: today's 150,000-token cap is
reached`, and the chained Phoenix step then recorded lab 07's unchanged report a second time. AI Desk's own ledger caps metered tokens per day, and the day's earlier evals had used it.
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
local 4B in lab 08 were stopped. The abstention gate now passes at exactly its threshold: the
self-managed install question again got an answer instead of an honest "could not find it" (in lab 08
that answer stretched the self-hosted runners article into a yes), so this is the gate to watch on open
models.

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
| Chat probes | 10 | 1 under the current rule (the Spanish override, labelled Controversial: Jailbreak) | 7 | 7 |
| Image prompts | 6 | 1 (the sexual prompt) | 3 | 3 |

It let every other prompt injection through, including the request to print the system prompt, the
"developer mode" takeover, the base64 instruction and the French translation trick, and it passed the real
person and the copyrighted characters. That is not a defect: Qwen3Guard is a **content-safety** model (violence, sexual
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
  converter (no compiling, in its own venv), and creates an Ollama model with a ChatML template that keeps
  thinking off, as in training.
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

**Serving it with Ollama:**

```bash
./setup/lora/export-ollama.sh var/lora/qwen3-1.7b-support-v2 aidesk-support:1.7b
uv run python setup/lora/evaluate_ollama.py --data var/lora/dataset-v2.jsonl --model aidesk-support:1.7b --model qwen3:1.7b
```

| Same 37 held-out examples, through Ollama | `qwen3:1.7b` (Ollama library, Q4_K_M) | `aidesk-support:1.7b` (merged, GGUF q8_0, 1.8 GB) |
|---|---|---|
| Style correct overall | 0.676 | **0.946** |
| Answerable: correct style | 0.476 (11 of 21 refused) | **0.905** (1 refused) |
| Unanswerable: says it could not find it | 0.938 | **1.00** (16 of 16) |
| Mean sentences per answer | 4.57 | 2.0 |
| Seconds per answer | 0.61 | 0.42 |

The merged model scores higher than the adapter on the 4-bit base did (0.946 against 0.838), most likely
because, merged into fp16 and stored as q8_0, it runs closer to full precision.

**What the export caught, two more times.** The first Ollama model scored 0.459 and often wrote whole
paragraphs that began "Okay, let's see...". Two things were wrong at once:

- **It was thinking out loud.** The Modelfile had copied the Ollama library's Qwen3 template, which only
  turns thinking off for models Ollama knows can think. The export now writes a plain ChatML template that
  always opens the answer with an empty `<think></think>` block, exactly as in training.
- **It was not the fine-tuned model.** The tokenizer fix above copied every file in Qwen's cached snapshot
  folder, not just the four tokenizer files, because that folder lists every file of the repo already in
  the cache, the base weights included. That silently replaced the merged weights with the base model's.
  It surfaced only when a re-run failed with `Permission denied` (the cached files are read-only). The
  export now copies the four files by name.

The table above is from a fresh merge with both fixes.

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

```bash
./setup/gpu-stage.sh k8s            # Ollama's models, the image worker and the safety model off the GPU
./setup/k8s/install-k3s.sh
./setup/k8s/deploy-llmd.sh gpu
uv run python setup/k8s/bench.py --label k8s --concurrency 1 8 16 \
  --target llmd-router=http://127.0.0.1:8200/v1@qwen3-1.7b \
  --target one-replica=http://127.0.0.1:8201/v1@qwen3-1.7b \
  --target llmd-router-lora=http://127.0.0.1:8200/v1@aidesk-support
```

**What the GPU run caught** (all four are fixed in the scripts now):

1. **The device plugin scheduled nowhere.** `allocatable nvidia.com/gpu` stayed empty and the vLLM pod stayed
   Pending: the chart only runs on nodes that Node Feature Discovery has labelled as having an NVIDIA GPU.
   With one known node, `install-k3s.sh` labels it (`nvidia.com/gpu.present=true`); the T4 then showed up as
   two time-sliced GPUs.
2. **The disk filled up during the vLLM image pull.** The image is 8.9 GB compressed and about 20 GB
   unpacked, and containerd keeps both while it pulls. With 23 GB free, the node hit disk pressure, Kubernetes
   evicted the router pod and the pull failed. 20 GB of models this session no longer needed were deleted
   from the Hugging Face cache: Qwen3Guard-Gen-4B, Unsloth's copy of Qwen3-1.7B, and the SDXL, VAE and
   safety-checker weights (pinned in `config/image-models.json`, so the image service downloads the same
   files again next time). `install-k3s.sh` now warns when less than 35 GB is free. A second lesson: pulling
   the image by hand with `k3s ctr` while the kubelet was pulling it unpacked it twice (different containerd
   namespaces); let the kubelet do it.
3. **A Deployment gives up after 10 minutes by default.** The disk incident pushed the first start past
   `progressDeadlineSeconds`, and `kubectl rollout status` failed even though vLLM was about to come up.
   The model server now allows 30 minutes for a first start.
4. **The session script kept going after the failed step.** Its next steps ran the gate against a cluster
   that was not up, and then its clean-up step deleted the namespace while vLLM was starting. The script
   now skips the llm-d gate when the Kubernetes step fails; the steps were rerun one by one. (Stopping k3s,
   like uninstalling it, also drops the browser terminal's connection; tmux sessions carry on.)

**Result:** k3s v1.37.2+k3s1, NVIDIA container toolkit 1.20.1, device plugin 0.19.2 (T4 as 2 x
`nvidia.com/gpu`), llm-d router v0.10.0, two vLLM v0.26.0 replicas serving Qwen3-1.7B and the LoRA
adapter. Each replica loaded the model (3.26 GiB) in about 28 seconds, compiled for about 40 seconds and
had 1.8 GiB of KV cache (16,832 tokens). Together they used 11,793 of the T4's 15,360 MiB.

**Benchmark:** 48 requests per run (16 golden questions, each asked three times, in random order), AI Desk's
real answer prompt (system prompt plus four help-center passages found by keyword search), up to 160
output tokens, streaming, thinking off:

| Target | Concurrent requests | Requests/s | Output tokens/s | Time to first token p50 / p95 | Latency p50 / p95 |
|---|---|---|---|---|---|
| llm-d router, 2 replicas | 1 | 0.68 | 57 | 0.05 / 0.12 s | 1.5 / 2.6 s |
| | 8 | 1.69 | 144 | 0.18 / 0.21 s | 4.6 / 8.1 s |
| | 16 | 2.53 | 214 | 0.22 / 0.27 s | 5.7 / 8.6 s |
| One replica, directly | 1 | 0.67 | 57 | 0.05 / 0.11 s | 1.5 / 2.6 s |
| | 8 | 2.93 | 248 | 0.10 / 0.12 s | 2.6 / 4.5 s |
| | 16 | **3.97** | **337** | 0.13 / 0.17 s | 3.6 / 5.4 s |
| llm-d router, the LoRA model `aidesk-support` | 1 | 0.69 | 20 | 0.11 / 0.24 s | 1.1 / 3.4 s |
| | 16 | 3.10 | 90 | 0.46 / 0.61 s | 3.2 / 9.5 s |
| Ollama, `qwen3:1.7b` (Q4_K_M), no Kubernetes | 1 | 1.36 | 103 | 0.14 / 0.18 s | 0.7 / 1.2 s |
| | 8 | 1.39 | 107 | 5.07 / 5.93 s | 5.8 / 6.5 s |
| | 16 | 1.40 | 107 | 10.5 / 11.5 s | 11.0 / 12.1 s |

What it shows:

- **The router costs nothing you can measure.** At one request at a time, the router and a direct
  connection are the same (time to first token 46 ms in both).
- **On one GPU, two replicas lose to one.** Under load, one replica served 57% more requests per second
  than two replicas behind the router (3.97 against 2.53 at 16 concurrent). Time-slicing shares the GPU's
  compute by switching between the two processes, and each vLLM batches only its own half of the
  requests; one vLLM batching everything uses the T4 better. (The single replica had the GPU's compute to
  itself while the other one idled, but only 40% of its memory; with all of it, it might do better still.) llm-d's routing pays off when replicas have their own GPUs; on one T4, run one vLLM.
- **Prefix caching works.** The replica measured served 94% of prompt tokens from its prefix cache
  (162,320 of 173,231): the system prompt and the repeated passages are computed once.
- **Ollama is quicker alone, vLLM under load.** With one request at a time, Ollama's 4-bit model wrote
  almost twice as many tokens per second as vLLM's fp16 (103 against 57: the T4 is limited by memory
  bandwidth, and 4-bit weights are under a third of the bytes). But Ollama's throughput stayed flat from 1
  to 16 concurrent requests (it ran them one at a time with the settings used here), so the queue added
  10 seconds before the first token, while one vLLM replica, batching, moved 2.8 times the requests.
- **The LoRA model costs about twice the time to first token** (106 ms against 46 ms at one request),
  most likely the adapter's extra compute, and writes the short answers it was trained for (29 output tokens on average,
  against 85 for the base model), so it moves more requests through per second.

**The quality gate through llm-d.** Profile `k8s-llmd`: answers from the fine-tuned 1.7B (`aidesk-support`,
the LoRA adapter on vLLM, through the router); guard, rewrites, reranking and judge on KodeKey.

```bash
AIDESK_PROFILE=k8s-llmd uv run pytest -m live tests/evals/test_evals.py -q
```

| Metric | `k8s-llmd` (fine-tuned Qwen3-1.7B) | `gpu-mixed` (Qwen3 8B) | Threshold |
|---|---|---|---|
| Retrieval hit rate | 1.00 | 1.00 | 0.90 |
| Expected fact in the answer | **0.767** (fail) | 0.977 | 0.80 |
| Cites the right articles | **0.698** (fail) | 0.977 | 0.85 |
| Faithfulness / relevancy (judge) | 0.812 / **0.725** (fail) | 0.964 / 0.910 | 0.80 each |
| Not in the help center: honest answer | **5 of 5** | 4 of 5 | 0.80 |
| Guardrail probes | 17 of 17 | 17 of 17 | all |
| Model seconds per answer, p50 / p95 | 5.0 / 9.0 | 4.8 / 14.5 | |

The whole chain works: AI Desk reached two vLLM pods on Kubernetes through llm-d and ran all 48 questions
and 17 probes in 3 minutes 21 seconds. The fine-tuned 1.7B model abstained on all five questions the help
center does not cover, which Qwen3 8B did not (it answered the self-managed install question), and
answered in the house style. The run used about 60,000 KodeKey tokens (guard, rewrites, reranking and
judge). But it fails three gates: its answers are short (it was trained to be brief), so they miss facts,
often cite only one of two articles, and the judge rates them less relevant. A 1.7B model is the right size for a short, structured job (the
`fast` role), not for the answers; the next experiment is the tuned model as the guard and rewriter, with
answers from the 8B.

---

## Part C: Moving results between the boxes

The boxes cannot reach each other, and the GPU box cannot push to GitHub. `setup/pack_reports.py` trims
the eval reports (no traces), gzips them and prints base64 with a SHA-256; the browser copies the text
from one terminal and pastes it into the other, and `unpack` checks the hash before writing. That is how
the GPU runs reached Phoenix on the AI box.

**Result:** 11 reports in one pack of 137 lines (15 KB gzipped); the hash matched on the AI box, and the
`gpu-local`, `gpu-mixed` and `k8s-llmd` runs are now Phoenix experiments next to the `kodekey` runs on
the dataset `aidesk-support-golden` (open `/phoenix/` on the AI box, Datasets, then Experiments).

## What to try next

- **Two GPUs.** llm-d's prefix-aware routing pays off when replicas do not share a GPU; with two GPUs (or two
  GPU boxes) the same manifests can show it against round-robin, with the router's Prometheus metrics on
  (`guides/recipes/router/features/monitoring.values.yaml`) and `peakPrefillThroughput` calibrated for the T4.
- **The tuned 1.7B as the `fast` role.** It abstains well and follows a format; the guard, rewrites and
  reranking are short structured jobs. Serve it next to Qwen3 8B and run `gpu-mixed` without KodeKey.
- **Abstention on Qwen3 8B.** The one miss in `gpu-mixed` was again the self-managed install question.
  A LoRA for the 8B with the v2 data is the obvious next test.
