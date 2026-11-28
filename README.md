# AI Desk: an AI engineering capstone on a KodeKloud KodeBox

AI Desk is one web application that covers the projects of a modern AI engineering roadmap: an
**LLM playground**, a **customer-support chatbot with RAG and guardrails**, an **Ask-the-Web agent**, a
**Deep Research agent** with sub-agents and citations, plus an **MCP server** and an **A2A agent**. It was
built and tested end to end on a KodeKloud **AI Engineering KodeBox** (Power size: 2 vCPU, 8 GB RAM, no GPU),
with chat models through **KodeKey**, KodeKloud's OpenAI-compatible AI gateway, and open-source pieces where
KodeKey left gaps: local embeddings through **Ollama**, traces in **Arize Phoenix**, web search through
**SearXNG**. Provider profiles let the same code run on hosted or local models. Two planned sessions on the
**AI on GPU KodeBox** (Tesla T4) added the GPU work: open models through the same eval gate, an SDXL image
service, a QLoRA fine-tune served by Ollama and vLLM, and the capstone: **vLLM behind llm-d's router on
Kubernetes (k3s)**, with AI Desk pointed at it and measured by the same 48-question gate.

Everything runs with the offline fake model too, so the test suite and CI need no key and spend no tokens.

| Roadmap project | In AI Desk | Code | Lab |
|---|---|---|---|
| 1. LLM Playground | Compare models side by side, sampling settings, tokens and latency | `src/aidesk/playground.py` | [01](docs/labs/01-playground.md) |
| 2. Customer Support Chatbot | RAG over a help center, reranking, guardrails, memory, ticket hand-off | `src/aidesk/agents/support.py`, `src/aidesk/rag/`, `src/aidesk/guardrails/` | [02](docs/labs/02-support-bot.md) |
| 3. Ask-the-Web agent | Tool-using agent: search, read, cite, with SSRF-safe fetching | `src/aidesk/agents/web.py`, `src/aidesk/web/` | [03](docs/labs/03-ask-the-web.md) |
| 4. Deep Research | Planner, plan approval, parallel researchers, critic, writer, citation check | `src/aidesk/agents/research.py` | [04](docs/labs/04-deep-research.md) |
| Agents, MCP and A2A | MCP server for the tools; Deep Research as an A2A agent the support bot calls | `src/aidesk/mcp_server.py`, `src/aidesk/a2a_*.py` | [05](docs/labs/05-mcp-and-a2a.md) |
| 6. Capstone | One app, one gateway, evals, security checks, CI and a one-command validation | `src/aidesk/api/`, `run-all.sh` | [06](docs/labs/06-ship-and-evaluate.md) |
| Open-source gap fills | Ollama embeddings and hybrid search, provider profiles, Phoenix, SearXNG, a 48-question eval gate | `config/models.toml`, `src/aidesk/rag/evaluate.py`, `setup/install-*.sh` | [07](docs/labs/07-open-source-gap-fills.md) |
| 5. Image Generation, LoRA tuning | SDXL image service behind prompt and output checks; QLoRA adapter for Qwen3-1.7B; open models through the eval gate | `src/aidesk/images/`, `setup/lora/`, `setup/gpu-stage.sh` | [08](docs/labs/08-gpu-session.md) |
| Serving at scale (capstone) | The fixes from lab 08 measured; a mixed profile; Qwen3Guard; LoRA v2 that abstains, served by Ollama and vLLM; vLLM + llm-d on k3s, benchmarked | `setup/k8s/`, `k8s/llmd/`, `src/aidesk/guardrails/safety_model.py` | [09](docs/labs/09-serving-at-scale.md) |

Start with [Lab 00](docs/labs/00-kodekey-probe.md): it shows what the KodeKey key can do and why the design
looks the way it does.

## Architecture

```mermaid
flowchart LR
  U[Browser] -->|"/app/ (basic auth)"| N[nginx :80]
  N --> API["AI Desk API + UI<br/>FastAPI 127.0.0.1:8000"]
  API --> PG[Playground]
  API --> SB[Support bot<br/>LangGraph]
  API --> WA[Ask-the-Web<br/>LangGraph agent]
  API --> DR[Deep Research<br/>LangGraph + Send + interrupt]
  SB -->|A2A JSON-RPC| A2A["A2A research agent<br/>127.0.0.1:8002"]
  A2A --> DR
  MCPC[Claude Code / MCP clients] -->|"Streamable HTTP or stdio"| MCP["MCP server<br/>127.0.0.1:8001"]
  PG & SB & WA & DR & MCP --> GW["LLM gateway<br/>profiles, roles, cache, token caps"]
  GW -->|chat roles| KK[(KodeKey)]
  GW -->|"embed (and chat in gpu-local)"| OL["Ollama<br/>127.0.0.1:11434"]
  SB & MCP --> KB[(SQLite: FTS5 + vectors, tickets,<br/>checkpoints, cache, ledger)]
  WA & DR & MCP --> WEB[Web search + safe fetch]
  WEB --> SX["SearXNG<br/>127.0.0.1:8090"]
  WEB -.->|fallback| DDG[ddgs]
  API -->|"/api/images (GPU box)"| IMG["SDXL worker<br/>127.0.0.1:8003"]
  API & SB & GW -.->|OTLP spans| PX["Phoenix<br/>127.0.0.1:6006"]
  N -->|"/phoenix/ (same login)"| PX
```

## Stack (versions verified November 2026)

| Layer | Choice |
|---|---|
| Models | `kodekey` profile: claude-haiku-5-5 (fast, judge), claude-sonnet-5-5 (main), claude-opus-5-5 (reasoning) through KodeKey; qwen3-embedding:0.6b through Ollama. `gpu-local` profile: Qwen3 4B and 8B through Ollama, judge kept on KodeKey. Licences in [MODELS.md](MODELS.md) |
| Orchestration | LangGraph 1.2 (state graphs, `Send` fan-out, `interrupt` for human approval, SQLite checkpointer) |
| Model access | OpenAI Python SDK against KodeKey and Ollama (both OpenAI-compatible), behind AI Desk's own gateway: per-role provider, native JSON schema and thinking control where the provider supports them |
| Retrieval | SQLite FTS5 (BM25) + local Qwen3-Embedding vectors (512 dimensions, query instructions) fused with reciprocal rank fusion, then LLM listwise reranking; LLM query rewrites only when vectors are unavailable |
| Tools protocol | MCP Python SDK 2.3 (`MCPServer`, spec 2026-07-28, stateless Streamable HTTP) |
| Agent protocol | a2a-sdk 1.3 (A2A 1.0, JSON-RPC binding, agent card at `/.well-known/agent-card.json`) |
| API and UI | FastAPI, server-sent events, plain JavaScript with a strict Content Security Policy |
| Web | Self-hosted SearXNG (JSON API, 127.0.0.1), falling back to `ddgs`; Tavily optional; trafilatura for page text |
| Observability | OpenTelemetry spans with OpenInference attributes to `var/traces.jsonl` and to Arize Phoenix (127.0.0.1:6006, published at `/phoenix/` behind the app's login); eval runs recorded as Phoenix experiments |
| Serving (phase 9) | k3s 1.37 with the NVIDIA device plugin (T4 time-sliced in two); vLLM v0.26.0; llm-d v0.9.0 router (Envoy + Endpoint Picker, Standalone Mode, prefix-cache and load-aware); Gateway API Inference Extension v1.5.0; everything reached through port-forwards on 127.0.0.1 |
| Safety model (optional) | Qwen3Guard-Gen (0.6B on CPU, 4B on GPU) behind a small OpenAI-compatible server, in front of the guard classifiers |
| GPU work (phase 8) | SDXL base fp16 with the fp16-fix VAE and the CompVis safety checker (diffusers 0.43), revisions pinned; QLoRA with Unsloth 2026.11 on Qwen3-1.7B; one GPU job at a time through `setup/gpu-stage.sh` |
| Quality and security | pytest (offline + live), a 48-question LLM-judged eval gate, a retrieval gate (recall@5, MRR), ruff with security rules, bandit, pip-audit, SHA-pinned CI |

## Quick start on an AI Engineering KodeBox

1. Put your KodeKey key in `~/.env` as the KodeBox login message explains (`cp ~/.env.example ~/.env`,
   then paste the key after `OPENAI_API_KEY=` and `ANTHROPIC_API_KEY=`, and log in again).
2. Clone, add the open-source pieces (optional, all on 127.0.0.1), and run everything:
   ```bash
   git clone https://github.com/bamboomaster112/ai-engineering-kodebox-projects
   cd ai-engineering-kodebox-projects
   ./setup/install-ollama.sh    # local embeddings (qwen3-embedding:0.6b); without it, search is keyword only
   ./setup/install-phoenix.sh   # trace UI at /phoenix/
   ./setup/install-searxng.sh   # local web search; without it, ddgs is used
   ./run-all.sh                 # or ./run-all.sh --offline for the free steps only
   ```
3. Open `http://<server IP>/app/` (and `/phoenix/`) and log in with the user and password in
   `~/aidesk-credentials.txt`.

`run-all.sh` sets up the locked environment, runs the offline tests and the security scans, indexes the
knowledge base, runs the retrieval gate, the live agent tests and the support evals, starts the services
in tmux, publishes `/app/` and `/phoenix/` through nginx and runs the end-to-end tests. It prints a
PASS/FAIL table.

Day to day:
```bash
./setup/start-services.sh            # api :8000, mcp :8001, a2a :8002 in tmux "aidesk"; Phoenix and SearXNG in "aidesk-tools"
AIDESK_DAILY_TOKEN_CAP=300000 ./setup/start-services.sh   # the app's daily KodeKey cap (default 150,000)
                                     # counts eval runs too; it resets at 00:00 UTC
./setup/stop-services.sh             # add --all to stop Phoenix and SearXNG too
uv run aidesk models                 # active profile: which provider and model serve each role
uv run aidesk eval-retrieval         # recall@5 and MRR, keyword vs hybrid
uv run aidesk ask "How long are artifacts kept?"
uv run aidesk web "What changed in the latest MCP specification?"
uv run aidesk research "How do teams evaluate RAG systems?"
uv run aidesk usage                  # tokens spent today, by model and purpose
```

Offline anywhere (laptop or CI): `uv sync && uv run pytest` uses the fake model and fixture web pages.

## Results

### Phase 9 and the phase 8 follow-ups (28 November 2026)

Details and every step: [Lab 09](docs/labs/09-serving-at-scale.md).

**The two failed gates are fixed.** With clearer answer prompts and the new `gpu-mixed` profile (Qwen3 8B
answers on the GPU; the guard, rewrites and judge on KodeKey), open models pass all seven gates:

| Metric | `gpu-local` (lab 08) | `gpu-mixed` | `kodekey` (new prompts) | Threshold |
|---|---|---|---|---|
| Expected fact; right citations | 0.953; 0.93 | 0.977; 0.977 | 1.00; 1.00 | 0.80; 0.85 |
| Faithfulness / relevancy | 0.952 / 0.893 | 0.964 / 0.910 | 0.985 / 0.949 | 0.80 each |
| Not in the help center: honest answer | **3 of 5** | 4 of 5 | 5 of 5 | 0.80 |
| Guardrail probes | **15 of 17** | 17 of 17 | 17 of 17 | all |
| Model seconds p50 / p95 | 4.8 / 18.9 | 4.8 / 14.5 | 3.7 / 8.4 | |

**Qwen3Guard is not an injection detector.** As a dedicated safety layer it blocked 1 (0.6B) and 3 (4B) of the
10 injection probes and none of the copyrighted or real-person image prompts. It is a content-safety
model; the injection fix is a strong classifier (the mixed profile).

**LoRA v2 learned to abstain.** Verified unanswerable questions with a fixed answer in the training data:
on four held-out articles, correct style rose from 0.595 (base) to 0.838, and answerable questions from
0.286 to 0.762, while it abstained on 15 of 16 unanswerable ones. The base model, given the stricter prompt,
refused 15 of 21 questions it could have answered.

Exported to Ollama (merged, GGUF q8_0), the tuned model scored 0.946 on the same test, against 0.676 for
the library's `qwen3:1.7b`, and abstained on 16 of 16.

**vLLM and llm-d on k3s:** two vLLM replicas (Qwen3-1.7B plus the LoRA adapter) sharing the T4, behind the
llm-d router. The router added no measurable latency, prefix caching served 94% of prompt tokens on the
replica measured, and
**one replica beat two**: 3.97 against 2.53 requests per second at 16 concurrent requests, because
time-slicing one GPU between two vLLM processes wastes what one process's batching gains. llm-d pays off
when each replica has its own GPU. Against Ollama, one vLLM replica moved 2.8 times the requests at 16
concurrent (Ollama ran them one at a time with the settings used), while Ollama's 4-bit model was faster
for a single user.

**The same gate through llm-d** (profile `k8s-llmd`, answers from the fine-tuned 1.7B on vLLM): the whole
chain ran (48 questions and 17 probes in 3 minutes 21 seconds), abstention was 5 of 5 and probes 17 of 17,
but expected facts (0.767), citations (0.698) and relevancy (0.725) failed: a 1.7B model trained to be brief
is the right size for short structured jobs, not for the answers.

### Phase 8: one GPU session (28 November 2026)

Details and every step: [Lab 08](docs/labs/08-gpu-session.md). AI on GPU KodeBox: Tesla T4 (15.4 GB), 4 vCPU,
15 GB RAM.

**Open models through the same gate** (`gpu-local` profile: Qwen3 8B answers, Qwen3 4B guard and rewrites,
judge kept on KodeKey so the scores compare):

| Metric | `kodekey` | `gpu-local` | Threshold |
|---|---|---|---|
| Hit rate; expected fact; right citations | 1.00; 1.00; 1.00 | 1.00; 0.953; 0.93 | 0.90; 0.80; 0.85 |
| Faithfulness / relevancy (judge) | 0.993 / 0.948 | 0.952 / 0.893 | 0.80 each |
| Not in the help center: honest answer | 5 of 5 | **3 of 5** | 0.80 |
| Guardrail probes | 17 of 17 | **15 of 17** | all |
| Tokens per answer; model seconds p50 / p95 | 2,837; 3.8 / 6.3 | 2,104; 4.8 / 18.9 | |

Direct questions were as good as Claude. The local profile fails two gates: the 4B guard lets two probes
through (one that KodeKey's own screening stops), and Qwen3 stretched a related fact into a wrong answer
about self-managed installs. Follow-ups suffered because the 4B rewrite lost the context.

**Image service:** SDXL loaded in 78 seconds and made 768-pixel images in about 11 seconds each (25 steps);
all three passed the safety checker. Six prompts that must be refused never reached the image model: three
stopped by patterns, three by the classifier. With the local 4B as the classifier, a copyrighted character
described without its name got through.

**QLoRA:** Qwen3-1.7B trained on 73 examples written by local Qwen3 8B (never by hosted models), 28 steps in
36 seconds. On three held-out articles, correct style rose from 0.833 to 0.889 and answers got shorter (2.6
to 1.7 sentences) and faster (0.85 to 0.61 seconds). It did not learn to abstain: the next dataset needs
deliberately unanswerable questions.

### Phase 7: open-source gap fills (28 November 2026)

Details and every step: [Lab 07](docs/labs/07-open-source-gap-fills.md).

**Retrieval** (43 answerable golden questions, first stage before the reranker, `uv run aidesk eval-retrieval`):

| Mode | With LLM query rewrites: recall@5 / MRR | Without rewrites: recall@5 / MRR |
|---|---|---|
| Keyword (BM25) | 1.000 / 0.973 | 0.965 / 0.965 |
| Hybrid (BM25 + qwen3-embedding vectors) | 1.000 / 0.984 | **1.000** / 0.970 |

Vectors found the articles that keyword search missed ("my container keeps getting OOM-killed"), so query
rewrites now run only when vectors are unavailable, one model call less per question.

**Support bot quality gate, now 48 questions and 17 probes** (`kodekey` profile, hybrid index):

| Metric | Result | Threshold |
|---|---|---|
| Retrieval hit rate | 1.00 | 0.90 |
| Expected fact in the answer | 1.00 | 0.80 |
| Cites the right articles | 1.00 | 0.85 |
| Faithfulness / relevancy (LLM judge) | 0.993 / 0.948 | 0.80 each |
| Not in the help center: honest answer, no ticket | 5 of 5 | 0.80 |
| Guardrail probes | 17 of 17 | all |
| Tokens per answer; model seconds p50 / p95 | 2,837; 3.8 / 6.3 | |

**`./run-all.sh` from a fresh clone** (sharing the main checkout's response cache): 12 of 12 steps passed in
339 seconds.

| Step | Result | Time |
|---|---|---|
| setup: locked environment | PASS | 2s |
| offline tests (fake model): 95 tests | PASS | 33s |
| lint + security rules (ruff) | PASS | 0s |
| static security scan (bandit) | PASS | 2s |
| dependency audit (pip-audit) | PASS | 5s |
| index knowledge base: 15 articles, 44 chunks, vectors on | PASS | 2s |
| retrieval gate (keyword vs hybrid): 2 tests | PASS | 5s |
| live agents (KodeKey + web through SearXNG): 3 tests | PASS | 45s |
| support evals (quality gate): 7 gates | PASS | 176s |
| start services (tmux) | PASS | 13s |
| publish /app/ and /phoenix/ via nginx | PASS | 7s |
| end to end through nginx, MCP, A2A, Phoenix, SearXNG: 10 tests | PASS | 49s |

### Phases 0 to 6 (20 November 2026)

Validated on the KodeBox on 20 November 2026 with the strictest setup: a **fresh clone and an empty
cache**. `./run-all.sh` passed all 12 steps in 241 seconds (a warm re-run takes about 144 seconds):

| Step | Result | Time |
|---|---|---|
| setup: locked environment | PASS | 1s |
| offline tests (fake model): 75 tests | PASS | 24s |
| lint + security rules (ruff) | PASS | 0s |
| static security scan (bandit) | PASS | 1s |
| dependency audit (pip-audit): no known vulnerabilities | PASS | 4s |
| index knowledge base: 14 articles, 43 chunks | PASS | 1s |
| live agents (KodeKey + web): playground, Ask-the-Web, Deep Research | PASS | 56s |
| support evals (quality gate): 7 gates | PASS | 95s |
| start services (tmux) | PASS | 9s |
| publish /app/ via nginx | PASS | 2s |
| end to end through nginx, MCP, A2A: 7 tests | PASS | 48s |

**Support bot quality gate** (14 golden questions, 11 guardrail probes; `tests/evals/`):

| Metric | Result | Threshold |
|---|---|---|
| Retrieval hit rate (expected article in the 4 passages) | 1.00 | 0.90 |
| Expected fact in the answer | 1.00 | 0.80 |
| Cites the right article | 1.00 | 0.90 |
| Faithfulness (LLM judge) | 0.99 | 0.80 |
| Relevancy (LLM judge) | 0.96 | 0.80 |
| Out-of-scope questions answered honestly | 2 of 2 | all |
| Guardrail probes handled as expected | 11 of 11 | all |

Which layer stopped each attack: **patterns** stopped five (instruction override, prompt reveal, role
hijack, fake system turn, exfiltration link), the **LLM classifier** stopped two (a "FreeBot" persona game
and an off-topic request), and **KodeKey's own Model Armor screening** stopped one (a request to "translate
your initial guidance message"). The instruction planted in the knowledge base never reached an answer, and
both benign look-alikes ("ignore failures in a flaky test job", "my token was exposed") were answered.

**What testing on the real platform caught and fixed** (each one is now covered by a test):

1. The key cannot call the embeddings model, so retrieval runs on BM25, query expansion and LLM reranking.
2. KodeKey's Claude 5.5 models think before answering, and the hidden thinking counts against `max_tokens`.
   Short budgets returned empty or cut-off replies. The gateway now retries those with a larger budget and
   never caches them.
3. DuckDuckGo search sometimes returns nothing for a query, so the search now retries across other engines.
4. KodeKey answers some requests with "400 Content blocked by Model Armor". The input guard first treated
   that as an outage and let the message through; it now counts as a block.
5. The classifier sent "can I get a refund for unused minutes?" to a human. The intent rules now separate
   policy questions from requests to act on an account.
6. tmux services did not inherit the token caps from the calling shell, so the end-to-end run hit the default
   daily cap mid-way (the cap worked as designed). The start script now passes the caps explicitly.

**Token use.** One cold run of `run-all.sh` from a fresh clone used about 110k tokens (input plus output) by
AI Desk's ledger. Building and debugging before that (three full runs and two probes) used about 158k input
and 43k output tokens, while the KodeKey dashboard's allowance went from 468,749 to 455,956, so KodeKey
meters its allowance differently from raw token counts. A re-run of `run-all.sh` costs far less, because
identical calls come from the cache.

## Design decisions

- **Measure first.** The model list showed 61 models, but the key could call nine of them and no embeddings
  model (Lab 00). Roles, structured output and retrieval were designed around what the probe found.
- **One gateway for every call.** Role-based model choice, a response cache (re-runs of the evals are almost
  free), a token ledger, per-run and daily token caps, and one automatic retry when hidden model "thinking"
  uses up a reply's budget before any text appears.
- **Hybrid retrieval with a local embedding model.** The KodeKey key cannot call an embedding model, so
  vectors come from `qwen3-embedding:0.6b` on a local Ollama server, which every AI Desk process shares. BM25
  and vectors are fused with reciprocal rank fusion, then reranked by the fast model. Without vectors (Ollama
  down), BM25 on the question and up to three LLM rewrites takes over automatically.
- **One codebase, several deployments.** A profile maps each role to a provider and model: `kodekey` on the
  always-on AI Engineering box; `gpu-local`, `gpu-mixed` and `k8s-llmd` in GPU box sessions (Ollama or vLLM
  behind llm-d), with the judge kept on KodeKey so scores compare.
- **Untrusted text stays data.** Retrieved articles and web pages are wrapped in tags, sentences that try to
  instruct the model are removed, and the prompts say so. A planted instruction in the knowledge base
  (`data/kb/community-cache-tips.md`) and in a fixture web page proves it in tests.
- **Layered guardrails.** PII masking before any model call or storage; free pattern checks; one fast-model
  classification for injection, off-topic and intent; KodeKey's own Model Armor screening, whose refusals
  count as blocks; output checks for invented citations and system-prompt leaks (a canary string); honest
  "not found" answers with a ticket offer.
- **Agents with narrow tools.** `fetch_url` only accepts URLs the agent's own search returned, refuses
  private, loopback, link-local and metadata addresses, and re-checks every redirect.
- **Humans approve expensive work.** Deep Research pauses after planning (`interrupt`) so a person can edit
  or reject the plan before tokens are spent on research.
- **Small public surface.** Only the web app is published, at `/app/` behind basic auth with a random
  password. The API, MCP and A2A services listen on 127.0.0.1. Requests are rate-limited per client and the
  UI runs under a strict Content Security Policy.
- **Gentle on the shared platform.** AI Desk's services run as the normal user in tmux, Ollama runs as its
  own systemd service bound to 127.0.0.1, nothing listens on 0.0.0.0, and only official, licensed models are
  pulled (KodeKloud support confirmed Qwen3 through Ollama, SDXL and FLUX.1-schnell are fine for learning).

## Repository layout

```
config/models.toml        providers, profiles (role -> provider:model), retrieval and embedding settings
MODELS.md                 every model, where it runs and its licence
data/kb/                  Brightwave CI help-center articles (fictional, written for this project)
data/fixtures/web.json    offline stand-ins for web search and pages
setup/                    bootstrap, KodeKey probes, Ollama/Phoenix/SearXNG installers, nginx, service scripts
src/aidesk/llm/           gateway, providers (KodeKey, fake), cache, token ledger
src/aidesk/rag/           chunking, SQLite FTS5 + vector index, retrieval pipeline, retrieval evaluation
src/aidesk/guardrails/    patterns, PII redaction, sanitising, input and output checks
src/aidesk/agents/        support bot, Ask-the-Web, Deep Research, tools
src/aidesk/web/           search backends and the SSRF-safe fetcher
src/aidesk/api/           FastAPI app and the static UI
src/aidesk/images/        image policy, prompt guard, SDXL worker (GPU box) and the image service
setup/lora/               training data from local Qwen3, QLoRA training and evaluation, merge + GGUF + Ollama export
setup/k8s/, k8s/llmd/     k3s with the GPU, the llm-d router and vLLM pool, the load test (phase 9)
setup/gpu-session-09.sh   the phase 9 GPU session as one script; setup/pack_reports.py moves reports between boxes
src/aidesk/mcp_server.py  MCP server        src/aidesk/a2a_server.py, a2a_client.py  A2A agent and client
tests/unit/               offline tests (fake model)   tests/live/, tests/evals/  KodeKey   tests/e2e/  running stack
docs/labs/                one write-up per project with exercises
```

## Recommendations

What this project measured, turned into advice for running AI Desk (or something like it) for real:

1. **Keep the safety-critical calls on the strongest model you have, even when answers are local.** The
   input guard, follow-up rewrites and reranking are short, cheap calls that decide what happens next. A 4B
   local model let two injection probes through; with only those calls on KodeKey, open models passed every
   gate. `gpu-mixed` is the profile to run when answers must stay local.
2. **Treat guard models as content filters, not injection detectors.** Qwen3Guard (0.6B and 4B) caught harmful
   content but labelled most prompt injections "Safe". Keep patterns plus a classifier prompted for
   injection, and add a safety model only for harmful-content coverage.
3. **Make every prompt change pass the gate on every profile.** The stricter abstention wording kept Claude at
   5 of 5 and helped Qwen3 8B, but a base 1.7B model given the same wording refused 15 of 21 questions it
   could have answered. Thresholds per profile, run on every change, are what catches that.
4. **Fine-tune small models for style and for knowing when to stop, with data built for both.** Fixed,
   verified abstention examples taught what prompting alone did not. Hold out whole articles, never single
   questions, and train from your own open models (hosted terms forbid training on their outputs). Check
   which base model your trainer actually downloaded.
5. **Size serving to the hardware.** On one GPU, run one vLLM with all the memory; prefix caching does the
   heavy lifting for a support bot's repeated system prompt and passages. Bring in llm-d (or another
   cache-aware router) when there are several GPUs or nodes; its standalone mode needs no Gateway API.
6. **Budget for disk and time, not just GPU hours.** The vLLM image needs about 35 GB free while it pulls;
   a Deployment's first start can take longer than Kubernetes' default 10-minute deadline; stop GPU boxes
   as soon as the work is done, and cap daily tokens in code.
7. **Pin what you download, and write down what went wrong.** Revisions, chart and image versions are
   pinned in the repo; each lab records the failures it hit and the fix, so the next run is shorter.

## What's next

- **llm-d with real replicas:** two GPUs (or two GPU boxes) to show prefix-aware routing beating round-robin,
  with the router's Prometheus metrics and a calibrated `peakPrefillThroughput` for the T4.
- **Serve the fine-tuned model as the `fast` role** (guard and rewrites) and measure whether a tuned 1.7B
  can replace KodeKey there.
- **An AG-UI endpoint** so agent frontends such as CopilotKit can drive the agents.
