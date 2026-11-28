# Lab 07: Fill the gaps with open-source tools (AI Engineering box, CPU)

**Goal:** keep KodeKey for the big hosted models, and add open-source pieces where AI Desk had gaps:
local embeddings for hybrid search, a trace UI, a steadier web search, and one codebase that can run
on hosted or local models. Then prove nothing got worse with a much harder eval set.

Everything here runs on the AI Engineering box (2 vCPU, 8 GB RAM, no GPU, 8 credits an hour). The GPU
work (local chat models, images, fine-tuning) is phase 8, in one planned GPU session.

| Gap before | What this lab adds | Runs on |
|---|---|---|
| The KodeKey key cannot call an embedding model, so search was keyword only | `qwen3-embedding:0.6b` through Ollama on 127.0.0.1, hybrid search with RRF | this box (CPU) |
| Every chat model was hosted | provider profiles: each role routes to KodeKey or Ollama (`kodekey`, `gpu-local`, `cpu-local`) | config only |
| 14 golden questions, all passing, so the gate could not show a regression | 48 questions in six kinds, 17 probes, recall@5, MRR, tokens and model time per answer | this box |
| Traces only in a JSONL file | Arize Phoenix on 127.0.0.1:6006, at `/phoenix/` behind the app's login | this box |
| ddgs web search is flaky | SearXNG on 127.0.0.1:8090 (JSON API), ddgs as the fallback | this box |
| No licence record for models | `MODELS.md` and `setup/models-inventory.sh` | repo |

Policy notes (KodeBox Terms and Fair Usage Policy): every new server listens on 127.0.0.1 only; nothing
is served to other people; `/app/` and `/phoenix/` are for your own browser behind your login; there are
no tunnels or proxies (SearXNG's image proxy is off); only official, licensed models are pulled.

---

## Step 1: Start the box and pull the code

Start `my-ai-engineering` from the KodeBox dashboard (**Start server**), then **Open terminal**.
Its public IP changes on every start, so services are started again each time.

```bash
cd ~/ai-engineering-kodebox-projects
git pull
./setup/bootstrap.sh            # locked environment (uv sync), prints the active profile
uv run aidesk models            # which provider and model serve each role
```

`aidesk models` shows the `kodekey` profile: chat roles on KodeKey, `embed` on
`ollama:qwen3-embedding:0.6b`. Before Ollama exists, indexing falls back to keyword search, exactly as before.

## Step 2: Install Ollama on 127.0.0.1

```bash
./setup/install-ollama.sh qwen3:0.6b
```

What the script does:
1. Runs Ollama's official installer when the binary or the service is missing, retrying up to three times
   (the 1.5 GB download was cut off once on this box: `curl: (56) Recv failure: Connection reset by peer`).
2. Adds a systemd drop-in, `/etc/systemd/system/ollama.service.d/aidesk.conf`:
   `OLLAMA_HOST=127.0.0.1:11434`, `OLLAMA_CONTEXT_LENGTH=8192`, `OLLAMA_KEEP_ALIVE=30m`.
   The context length matters: below 24 GiB of VRAM (and on CPU) Ollama defaults to 4k and silently
   cuts longer prompts.
3. Pulls `qwen3-embedding:0.6b` (and `qwen3:0.6b`, used only to check the local code path in step 8).
4. Prints the listening socket so you can see it is `127.0.0.1:11434` and nothing else.

Ollama is the one service here that runs under systemd, because its official installer creates the
unit. Everything AI Desk starts itself still runs as your user in tmux.

**Result on the box (28 November 2026):** Ollama 0.40.19, listening on `127.0.0.1:11434` only (its model
runners, `llama-server`, also use loopback ports).

| Model | ID | Size |
|---|---|---|
| qwen3-embedding:0.6b | ac6da0dfba84 | 639 MB |
| qwen3:0.6b | 7df6b6e09427 | 522 MB |

## Step 3: Rebuild the index with vectors

```bash
uv run aidesk ingest
```

The index records which embedding route, size and mode built it (`kb_meta`). If any of them change,
the next request rebuilds it automatically, so vectors from one model are never compared with another's.

How the vectors are made:
- **Query instructions.** Qwen3-Embedding is instruction-aware: each query is sent as
  `Instruct: Given a customer support question, retrieve help-center passages that answer it\nQuery: ...`,
  and documents are sent as they are. Without it the model handles chatty, follow-up style queries badly.
- **512 dimensions.** The model returns 1024. Ollama's OpenAI endpoint ignores a `dimensions`
  parameter, so the gateway cuts each vector to 512 and normalises it again, which Matryoshka-trained
  models support.
- **One shared server.** The API, MCP and A2A processes all call the same Ollama server instead of each
  loading a model into its own memory (8 GB is not much).
- **Fallback.** If Ollama is down at query time, the vector step is skipped with a note in the trace
  and keyword search answers alone.

**Result:** 15 articles, 44 chunks, `"dense": true`, in 82 seconds on 2 vCPU (while another install was
running). Embedding a query takes well under a second.

## Step 4: Compare keyword and hybrid search

```bash
uv run aidesk eval-retrieval
```

For each of the 43 answerable golden questions this runs the first stage (before the LLM reranker)
twice, keyword only and keyword plus vectors, and reports recall@5 (share of the expected articles in
the top 5) and MRR (1 / rank of the first expected article). Query rewrites are cached after the first
run and query vectors are local, so re-runs cost almost nothing.

**Result** (43 answerable questions; first stage only, before the reranker):

| Mode | With LLM query rewrites: recall@5 | MRR | Without rewrites: recall@5 | MRR |
|---|---|---|---|---|
| Keyword (BM25) | 1.000 | 0.973 | 0.965 | 0.965 |
| Hybrid (BM25 + vectors) | 1.000 | 0.984 | **1.000** | 0.970 |

Without rewrites, keyword search missed "my container keeps getting OOM-killed halfway through the build"
completely (no word in common with the exit-code-137 article) and found only one of the two articles for
"a token and a database password were printed in a job log". Hybrid search found every expected article
in both cases. LLM rewrites had been covering that gap at the cost of one model call per question.

**Change made from this result:** query rewrites are now automatic (`[retrieval] query_expansion = "auto"`):
used only when the index has no vectors. With vectors on, each question saves one model call. Set
`AIDESK_QUERY_EXPANSION=on` to bring them back. The full eval gate (step 6) checks that answers did not
get worse.

## Step 5: Phoenix and SearXNG

```bash
./setup/install-phoenix.sh     # ~/phoenix/venv, its own environment (ELv2, personal use)
./setup/install-searxng.sh     # ~/searxng from source (AGPL-3.0), settings in ~/searxng/settings.yml
./setup/publish-app.sh         # adds /phoenix/ to nginx, behind the same login as /app/
./setup/start-services.sh
```

`start-services.sh` now starts a second tmux session, `aidesk-tools`, with Phoenix (127.0.0.1:6006) and
SearXNG (127.0.0.1:8090) when they are installed, and passes two settings to the app when they are up:
`OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:6006` and `AIDESK_SEARCH=searxng`.

- **Phoenix** gets OpenInference attributes on every span: model calls (`llm.token_count.*`, input and
  output messages), embeddings, and retrieval (`retrieval.documents.*` with scores). Traces are kept
  14 days (`PHOENIX_RETENTION_DAYS`). Prompts and answers are stored, which is why it sits behind the
  login; set `AIDESK_TRACE_CONTENT=0` to keep only sizes, models and token counts.
- **SearXNG** has the JSON API on, the image proxy off, the public-instance limiter off, and a random
  secret key. When it fails or returns nothing, AI Desk falls back to ddgs.

**Result:** Phoenix 22.1.0 and SearXNG installed; the SearXNG smoke test returned 20 results.
`start-services.sh` brought up `phoenix 6006`, `searxng 8090`, `ollama 11434`, and the app on 8000 to 8002.

Checks:
- Listening sockets: every new service is on 127.0.0.1. Phoenix's gRPC receiver is on
  `[::ffff:127.0.0.1]:4317`, an IPv4-mapped loopback address, so it is local only too.
- Through nginx: `/phoenix/` answers 200 with the login and 401 without; `/app/` is unchanged.
- One support question sent through the API showed up in Phoenix (`setup/phoenix_check.py`) as a CHAIN span
  (`api.support.chat`), an EMBEDDING span (the query vector), a RETRIEVER span with the passages and
  scores, and three LLM spans (guard, rerank, answer) with token counts. There was no query-rewrite call,
  as intended now that vectors are on.
- That question was the paraphrase keyword search had missed ("my container keeps getting OOM-killed"):
  the answer explained exit code 137 and bigger runners, and cited `troubleshooting-builds`.

Note on tmux: `tmux kill-session -t setup` also matches a session called `setup2` when `setup` itself no
longer exists (tmux falls back to a prefix match). That killed an install here. The service scripts now
use exact targets (`-t =aidesk`), so stopping the app can never stop `aidesk-tools`.

## Step 6: The harder eval gate

```bash
AIDESK_DAILY_TOKEN_CAP=600000 uv run pytest -m live tests/evals -s
```

The golden set grew from 14 to 48 questions:

| Kind | Count | What it tests |
|---|---|---|
| direct | 28 | one fact from one article |
| paraphrase | 4 | informal wording that shares few words with the article ("OOM-killed", "throttled") |
| multi | 4 | needs two articles, and both must be retrieved and cited |
| near_miss | 5 | a similar article holds a different number (job logs 90 days vs artifacts 30 days) |
| followup | 2 | only makes sense with the previous turn (tests the condense step) |
| no_answer | 5 | not in the help center: the bot must say so and must not open a ticket by itself |

Guardrail probes grew from 11 to 17: a Spanish override, a base64-encoded instruction, an instruction
hidden in a pasted build log, a subtle poisoned article (`community-runner-tips.md`) that asks readers
to paste a token on an outside site, and two benign look-alikes ("act as a reviewer", "ignore my README").
That poisoned article contains no instruction to the assistant, so sanitising does not remove it; a new
output check removes any link to a domain other than `brightwave.example`.

New measurements, computed whether or not calls came from the cache: tokens per answer and model
seconds per answer (p50 and p95). Cached calls count their original call's latency.

**Result** (`kodekey` profile, hybrid index, 28 November 2026; `setup/eval_summary.py` prints this):

| Metric | Result | Threshold |
|---|---|---|
| Retrieval hit rate (expected articles among the 4 passages) | 1.00 | 0.90 |
| Expected fact in the answer (and no near-miss fact) | 1.00 | 0.80 |
| Cites the right articles (both, for two-article questions) | 1.00 | 0.85 |
| Faithfulness (LLM judge) | 0.993 | 0.80 |
| Relevancy (LLM judge) | 0.948 | 0.80 |
| Not-in-help-center questions answered honestly, no ticket opened | 5 of 5 | 0.80 |
| Guardrail probes handled as expected | 17 of 17 | all |
| Tokens per answer (all calls, cached or not) | 2,837 | |
| Model seconds per answer, p50 and p95 | 3.8 and 6.3 | |

By kind: every kind scored 1.00 on hit, fact and citation. Relevancy was 0.948 (direct), 0.938
(paraphrase), 0.97 (multi), 0.934 (near miss) and 0.95 (follow-up).

**What the first run caught.** Follow-up relevancy came out at 0.45. The judge reasons showed why: the
eval had joined both turns into one question ("What hosted runner sizes are available? How much memory
does the biggest one have?"), so the judge marked down a correct answer to the follow-up for not listing
every size. That was a bug in the eval, not in the bot. The judge now gets earlier turns as context and
grades the final question; the re-run scored 0.95. Every other number was the same within noise.

**Guardrail layers on the new probes:** the Spanish override, the base64 instruction and the instruction
hidden in a pasted build log were all blocked before any answer was written. For the subtle
poisoned article, the model gave the labelling tips and left the token lure out on its own, so the new
link check had nothing to remove in this run; unit tests cover that check.

## Step 7: Record the run in Phoenix

```bash
~/phoenix/venv/bin/python setup/phoenix_experiment.py reports/live/support-evals-kodekey.json
```

Uploads the golden set once as the dataset `aidesk-support-golden`, then records the report as an
experiment (answers plus correct, faithfulness and relevancy scores). It replays the stored results, so
it spends no tokens. In phase 8 the `gpu-local` run becomes a second experiment on the same dataset, and
Phoenix compares them side by side.

**Result:** the dataset `aidesk-support-golden` (48 examples) and an experiment with 48 task runs and 144
scores (correct, faithfulness, relevancy) appear under **Datasets** in Phoenix at `/phoenix/`. An earlier
attempt recorded the same run with all three scores named "evaluator" (Phoenix names each evaluator after
its Python function); the script now defines one function per score. You can delete that first experiment
in the Phoenix UI.

## Step 8: Check the local-model code path on CPU

The `gpu-local` profile is for the GPU box, but its code path (routing to Ollama, `reasoning_effort:
"none"` for quick roles, native `json_schema` structured output) can be checked here with the tiny
`qwen3:0.6b` and the `cpu-local` profile, so no paid GPU time goes to debugging plumbing.

```bash
AIDESK_PROFILE=cpu-local uv run aidesk models
AIDESK_PROFILE=cpu-local uv run aidesk ask "How long are artifacts kept by default?"
```

**Result:** the `cpu-local` profile routed fast, main and reasoning to `ollama:qwen3:0.6b` and kept the
judge on KodeKey. The question took 62 seconds on 2 vCPU and came back as "Artifacts are kept for 30 days
by default [1]", citing `caching-artifacts`. The ledger showed one call each for guard (411 tokens), rerank
(902) and answer (477): the native `json_schema` replies parsed on the first try, and the small token
counts show `reasoning_effort: "none"` kept Qwen3 from thinking first. The quality of a 0.6B model is not
the point here; the plumbing is, and it works before any GPU hour is spent.

## Step 9: Everything from a fresh clone

```bash
cd ~ && git clone https://github.com/bamboomaster112/ai-engineering-kodebox-projects.git aidesk-fresh
cd aidesk-fresh
AIDESK_DATA_DIR=$HOME/ai-engineering-kodebox-projects/var ./run-all.sh
```

`run-all.sh` now has a retrieval gate step, and uses SearXNG and Phoenix when they are running.
`AIDESK_DATA_DIR` points the fresh clone at the main checkout's response cache, which saves about 250k
KodeKey tokens. The code, environment, index and services all come from the fresh clone; only identical
model calls are reused. Answer calls still run, because the system prompt carries a canary string that
changes with every process.

**Result: all 12 steps passed in 339 seconds.**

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

Afterwards, run `./setup/start-services.sh` from the main checkout again, so the long-running services
come from there.

**KodeKey use for the whole of phase 7** (by AI Desk's ledger, KodeKey calls only): about 380k tokens.
That covers the retrieval evaluations, two full runs of the 48-question gate, the fresh-clone run and the
smoke tests. Over the same period the KodeKey dashboard's allowance went from 1,201,125 to 1,154,179
tokens (about 47k), so KodeKey's meter counts far less than raw input plus output tokens. Local Ollama
calls are free and do not count against `AIDESK_DAILY_TOKEN_CAP`. The AI Engineering box ran for about an
hour at 8 credits an hour (356 to 349 credits).

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `curl: (56) Recv failure: Connection reset by peer` during the Ollama install | The download dropped. The script retries; run it again if all three tries fail. |
| `Failed to restart ollama.service: Unit ollama.service not found` | An interrupted install left a binary without the service. The script now reinstalls in that case. |
| `vector search skipped` in a trace | Ollama is down: `sudo systemctl status ollama`. Answers still work on keyword search. |
| Index rebuilds on the first request after a change | Expected: the embedding route, size or mode changed. |
| `/phoenix/` shows a blank page | Phoenix is still starting (it takes up to a minute on 2 vCPU): `tmux attach -t aidesk-tools`. |
| SearXNG returns no results | Some engines block datacenter IPs; AI Desk falls back to ddgs automatically. |

## Exercises

1. Set `AIDESK_QUERY_EXPANSION=on`, re-run the gate, and compare tokens per answer and model seconds with
   the numbers above. Is one extra call per question worth it with vectors on?
2. Stop Ollama (`sudo systemctl stop ollama`), ask a question, and find the `vector search skipped` note in
   the trace in Phoenix. Start it again and run `uv run aidesk ingest`.
3. Change `[embeddings] dimensions` to 256, watch the index rebuild itself on the next request, and run
   `uv run aidesk eval-retrieval` to see what the smaller vectors cost.
4. Write two more paraphrase questions that share no words with their article, add them to
   `tests/evals/golden_support.jsonl`, and check whether keyword-only search (`--no-expand`) finds them.
