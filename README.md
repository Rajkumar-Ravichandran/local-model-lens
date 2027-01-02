# LocalModelLens

LocalModelLens compares local language models on the same controlled workload. It reports correctness, abstention, token counts, latency, and paired uncertainty. It uses Ollama on loopback. It does not need a hosted API key.

The first study uses synthetic directed graph paths. Each source group has one answerable query and one paired query with a missing final step. The benchmark varies path depth and connected dead-end branch count. Development and evaluation groups use disjoint entity IDs. The task tests a narrow capability. It does not measure broad reasoning, coding, factuality, or safety.

## Research context

The recent [Marlin repository](https://github.com/simeronAI/marlin) publishes open model weights and raw evaluation files. Its [paper](https://arxiv.org/abs/2612.39723) describes recurrent KV memory for looped language models. LocalModelLens takes a separate approach: compare selected models on a fixed, local evidence workload. It does not reproduce Marlin training or claim that a result proves the effect of its architecture.

Agent tool-output reduction is a second current problem. [Context Mode](https://github.com/mksglu/context-mode) stores large local tool outputs and returns selected portions to the agent. Its published adoption data records 10,012 new GitHub stars from 27 November to 26 December 2026. This project tests a narrow part of that problem: whether a local model keeps exact lookup and abstention accuracy when structured JSONL tool output is reduced. It does not reproduce Context Mode or test its sandbox, storage, or agent integrations.

## Requirements

- Python 3.13 or newer
- Ollama for model-backed runs
- No account, hosted endpoint, API key, or GitHub Actions

Create the local environment and install the project tools:

```bash
uv sync --extra test
```

## Generate the fixed dataset

```bash
uv run local-model-lens generate --out artifacts/data
```

The default dataset has 80 development groups and 80 held-out evaluation groups. Each split has five groups in each path-depth and dead-end branch-count cell. Each group has two questions. The tool writes model inputs and gold answers to separate files and records a digest in `manifest.json`. It does not replace existing output files. Use `--force` only when you intend to replace them.

## Run local models

The default endpoint is `http://127.0.0.1:11434`. The runner accepts only loopback HTTP endpoints, does not follow redirects, and reads model digest and runtime version before it starts. It records temperature (default `0`) and seed (default `20270101`) with each run. It does not retry failed calls.

The default `--think-mode disabled` setting asks Ollama not to return a separate thinking trace. It does not prove that the model did no internal reasoning. The tool never saves thinking traces. Use `--think-mode enabled` to request them. Thinking tokens count against the output cap, so a short cap can stop the model before its final JSON answer. Use `--think-mode automatic` to let Ollama apply the model default. The runner sets the same 4,096-token context for both models. It records the thinking mode, output cap, context length, temperature, and seed. See [Ollama thinking controls](https://docs.ollama.com/capabilities/thinking).

```bash
uv run local-model-lens run \
  --data artifacts/data \
  --model qwen3.5:4b \
  --split eval \
  --think-mode disabled \
  --warmups 2 \
  --out artifacts/qwen-run.json

uv run local-model-lens score \
  --data artifacts/data \
  --run artifacts/qwen-run.json \
  --out artifacts/qwen-score.json
```

To add the Marlin model, run the command below. It downloads and starts the model. Then check its exact installed name with `ollama list`:

```bash
ollama run hf.co/SimeronAI/Marlin-4B

uv run local-model-lens run \
  --data artifacts/data \
  --model hf.co/SimeronAI/Marlin-4B \
  --split eval \
  --think-mode disabled \
  --warmups 2 \
  --out artifacts/marlin-run.json

uv run local-model-lens compare \
  --data artifacts/data \
  --first artifacts/qwen-run.json \
  --second artifacts/marlin-run.json \
  --json-out artifacts/comparison.json \
  --html-out artifacts/comparison.html
```

Use the exact model name shown by `ollama list` if it differs. The run records the model digest, reported quantization, runtime version, Python version, device platform, decoding limit, warm-up count, dataset digest, response hashes, per-request timings, and bounded answer fields. It does not save complete model responses or prompts.

Use different seeds to measure run-to-run variation for one model. Keep the model digest, runtime, dataset, split, temperature, and other inference settings fixed. The summary uses a two-way bootstrap over seeds and paired source groups. It reports each run, quality intervals, efficiency variation, and normalized answer agreement.

```bash
uv run local-model-lens run --data artifacts/graph-branch-data --model qwen3.5:4b --split eval \
  --seed 11 --temperature 0 --out artifacts/qwen-seed-11.json
uv run local-model-lens run --data artifacts/graph-branch-data --model qwen3.5:4b --split eval \
  --seed 22 --temperature 0 --out artifacts/qwen-seed-22.json
uv run local-model-lens run-replicates --data artifacts/graph-branch-data \
  --run artifacts/qwen-seed-11.json --run artifacts/qwen-seed-22.json \
  --out artifacts/qwen-replicates.json
```

## Offline check

```bash
uv run local-model-lens generate --out artifacts/fixture-data
uv run local-model-lens run --data artifacts/fixture-data --model fixture --split eval --warmups 0 --fixture --out artifacts/fixture-run.json
uv run local-model-lens score --data artifacts/fixture-data --run artifacts/fixture-run.json --out artifacts/fixture-score.json
uv run pytest
```

The fixture returns the expected answers. It checks the pipeline only. It is not model evidence.

## Tool-output context study

This second study uses generated JSONL records. It compares full output, the first 25% of records, the last 25%, and exact `request_id` extraction. The held-out set balances 32, 128, or 512 background records plus one target record, and three target positions (front, middle, and back). Whole-record truncation keeps the ceiling of one quarter of the total rows. Every group pairs one supported lookup with one missing-ID question. The extraction rule uses only the query key, not the hidden answer.

```bash
uv run local-model-lens context-generate --out artifacts/tool-context-data --groups-per-split 36
uv run local-model-lens context-run --data artifacts/tool-context-data --condition raw \
  --model qwen3.5:4b --warmups 1 --out artifacts/tool-context-raw.json
uv run local-model-lens context-run --data artifacts/tool-context-data --condition exact_key \
  --model qwen3.5:4b --warmups 1 --out artifacts/tool-context-exact.json
uv run local-model-lens context-compare --data artifacts/tool-context-data \
  --first artifacts/tool-context-raw.json --second artifacts/tool-context-exact.json \
  --json-out artifacts/tool-context-comparison.json \
  --html-out artifacts/tool-context-comparison.html
```

Run the same model digest, split, and inference settings for both conditions. Reports show answer quality, evidence retention, context bytes, Ollama prompt tokens, context-limit saturation, size and position slices, and paired source-group intervals. All output stays local. The benchmark does not measure arbitrary logs, unstructured output, semantic retrieval, long-session behavior, or broad model quality. See [the protocol and limits](docs/TOOL_OUTPUT_CONTEXT.md).

### Measured tool-output result

The 72-case held-out run used Qwen 3.5 4B, model digest `7f3251fa6878a78a606bcb3c074283306e5ad2ea411a7774a9dd98a4bc7f2d13`, NVFP4 quantization, Ollama 0.40.26, and a configured 4,096-token context. Raw output and exact-key extraction both scored 100% on this synthetic set. Exact-key extraction retained the target or the explicit no-match result in every case, reduced mean context bytes by 99.73%, and reduced mean Ollama prompt tokens from 9,232.9 to 93.7. This is no observed loss on 36 paired groups; it does not establish equivalence on other tasks or models.

Head and tail truncation each removed about 74.7% of bytes but retained required evidence in 16.7% of cases. Supported-lookup accuracy was 36.1% with head truncation and 41.7% with tail truncation, versus 100% with raw output. The paired raw-minus-head accuracy difference was 31.9 percentage points (95% group-bootstrap interval 23.6 to 40.3); the raw-minus-tail difference was 29.2 points (20.8 to 37.5). Raw prompt token counts met or exceeded the 4,096-token setting in 66.7% of cases. Ollama reports prompt token counts above that setting for some cases; this benchmark does not identify which records the runtime retained.

Open the [full comparison report](results/2027-01-01/tool-context/raw-vs-exact.html), or inspect the [head](results/2027-01-01/tool-context/raw-vs-head.html) and [tail](results/2027-01-01/tool-context/raw-vs-tail.html) comparisons. The complete method and recorded values are in [RESULTS.md](results/2027-01-01/tool-context/RESULTS.md). The default generated quick dataset has 18 groups per split. The saved result uses 36; reproduce it with `--groups-per-split 36`.

## Query-aware record retrieval

A separate study tests BM25 retrieval for natural-language lookups in generated incident JSONL. It
adds a transparent retrieval baseline to current context-reduction work such as
[Headroom](https://github.com/headroomlabs-ai/headroom). It compares full output, head and tail
truncation, and a top-eight BM25 context. Each group pairs one present incident with one absent
combination. The model must answer `UNKNOWN` when a partial result does not show a match; only
complete output can establish `NOT_FOUND`. It does not test embeddings or general semantic search.
The runner also records a deterministic gate that changes an explicit `NOT_FOUND` answer to
`UNKNOWN` when the supplied context is partial. Two local models now use the same held-out data.
Both models missed all 36 absent-record questions under BM25 before the gate; the gate changed these
answers to `UNKNOWN`. This is one synthetic study, not a general safety result. Reports keep raw
model behavior beside gated metrics and state what the gate does not cover.
Read the [protocol, commands, and limits](docs/QUERY_AWARE_RETRIEVAL.md), the
[measured results](results/2027-01-01/query-retrieval/RESULTS.md), or open the
[Qwen comparison](results/2027-01-01/query-retrieval/comparison.html),
[Marlin comparison](results/2027-01-01/query-retrieval/marlin-comparison.html), or the
[five-seed repeat study](results/2027-01-01/query-retrieval-replicates/RESULTS.md).
The retrieval runner records temperature and seed. For stochastic runs, use distinct seeds and
summarize repeat variability with [the replicate protocol](docs/REPLICATE_RUNS.md).

## Measured local result

On 2027-01-01, the same 160 held-out cases ran on Qwen 3.5 4B and Marlin 4B. The local run used Ollama 0.40.26, a 4,096-token context, a 128-token output cap, and hidden thinking output. It used 80 paired source groups.

| Measure | Qwen 3.5 4B | Marlin 4B |
| --- | ---: | ---: |
| Accuracy | 96.25% | 90.63% |
| Answerable accuracy | 98.75% | 100.00% |
| Correct abstention rate | 93.75% | 81.25% |
| Generated tokens per second | 33.37 | 44.50 |
| Mean client time per case | 1,135 ms | 1,216 ms |

Qwen total accuracy was 5.63 percentage points higher (paired 95% source-group bootstrap interval: 1.88 to 9.38 points). Its answerable accuracy was 1.25 points lower (interval: -3.75 to 0 points), while its correct abstention rate was 12.50 points higher (interval: 6.25 to 20 points). This shows why total accuracy alone can hide a trade-off between answering and abstaining. Marlin had higher token throughput. This is one run on one Mac. The models used different quantizations: NVFP4 and Q4_K_M. The result does not isolate Marlin's architecture or predict performance on other devices.

Open the [standalone HTML report](results/2027-01-01/qwen-vs-marlin.html), [comparison JSON](results/2027-01-01/comparison.json), [Qwen run](results/2027-01-01/qwen35-4b-run.json), or [Marlin run](results/2027-01-01/marlin-4b-run.json). The report includes model digests, the dataset digest, per-difficulty results, and limitations. Regenerate the dataset with the documented default seed before replay.

The [three-seed repeat study](results/2027-01-02/graph-replicates/RESULTS.md) adds two seeded runs per model and reports run-to-run variation. It includes the original run as seed `20270101` because its recorded model digest and runtime match the new runs.

## Interpretation

The comparison interval resamples complete source groups, so the answerable and missing-step questions stay paired. The report also shows answerable accuracy by path depth and dead-end branch count. Accuracy, latency, output-token counts, and memory are separate measures. A single run on one device is descriptive. Runtime-reported timing and memory values are not independent hardware measurements. Different model templates and quantization can limit a direct comparison. The report shows these limits and does not combine measurements into one score.

The benchmark does not reproduce the six-exam Marlin evaluation. It evaluates a controlled synthetic task and must not be used to make broad model-quality claims.

See [`PLAN.md`](PLAN.md) for the protocol, acceptance checks, and risks. See [`CHANGELOG.md`](CHANGELOG.md) for dated changes.
