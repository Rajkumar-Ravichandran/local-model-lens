# Query-aware retrieval study

## Research question

When a local agent receives a large JSONL tool result, can a query-aware lexical retriever keep the
record needed for a natural-language lookup while sending less data to the model? The study also
checks a safety limit: a partial result can not prove that a record is absent.

This study responds to current work on reducing agent context, including
[Headroom](https://github.com/headroomlabs-ai/headroom). It adds a transparent BM25 retrieval
baseline to LocalModelLens. It does not reproduce a third-party compressor or claim that BM25 is
semantic search.

## Data and split

The generator creates paired development and held-out evaluation groups. Each group has one JSONL
output and two questions:

- A natural-language description identifies one record by service, region, and incident category.
- A second question names a combination that is absent from the full output. Each named value still
  appears in the output, so the negative case requires checking the complete combination.

Each record has an event ID, service, region, category, status, and short summary. The generator
crosses 32, 128, or 512 background records with a target at the front, middle, or back. Each split
has 36 independent groups, with four groups in each size-position cell. The two cases in one group
share the same source output. Inputs and answers are stored separately. The loader checks a digest
and regenerates the deterministic protocol.

## Retrieval and comparison

| Condition | Rule | Limitation |
| --- | --- | --- |
| `raw` | Give the full JSONL output to the model. | Uses the most context. |
| `head_25pct` | Keep the first ceiling of one quarter of the records. | Can remove a target later in the output. |
| `tail_25pct` | Keep the last ceiling of one quarter of the records. | Can remove an earlier target. |
| `bm25_top8` | Rank records with BM25 over query and JSONL text. Keep up to eight positive-score records. | Lexical ranking can miss relevant records and has no proof of absence. |

BM25 uses lower-case letter and digit tokens, a small fixed stop-word list, `k1=1.5`, and `b=0.75`.
It uses the Python standard library. Ties keep source order. Selected records return to source order
before the model sees them. The retriever does not use gold answers or labels.

The prompt identifies whether the context is complete. If a partial context contains no exact
matching record, the expected answer is `UNKNOWN`. The model must use `NOT_FOUND` only when the
full output is present and has no match. For a positive query, the status is answerable when the
target record remains in the selected context.

Every run also records a deterministic negative-claim gate. It changes an exact `NOT_FOUND` answer
to `UNKNOWN` when the runner supplied only partial context. Scoring reports the raw model prediction
and the gated result separately. The gate does not check a claimed status against a record, detect
other unsupported text, or prove that a full source context survived Ollama truncation.

The report includes raw and gated context-policy accuracy, positive-query status accuracy against
full-data gold, safe abstention on missing records, target-evidence retention, context completeness,
context bytes, runtime-reported prompt tokens, and size-position slices. A safe `UNKNOWN` can be
correct for a partial context while still counting as a missed positive answer. For a positive
query, evidence is retained when the target event ID is present. For an absent query, evidence is
retained only when the full output is present. Comparisons resample paired source groups. Use the
same model digest and inference settings in both runs.

## Recorded local result

The checked-in run uses 36 held-out source groups and 72 questions, with `qwen3.5:4b` digest
`7f3251fa6878a78a606bcb3c074283306e5ad2ea411a7774a9dd98a4bc7f2d13`, Ollama 0.40.26, a 4096
context setting, and disabled thinking. The full output condition scored 87.5% overall, 77.8% on
positive questions, and 97.2% on safe abstention for absent combinations. Its mean prompt count was
13,033 tokens, and 66.7% of requests met or exceeded the configured context length. Ollama can
truncate these requests; the runner cannot identify which source rows remained in the model input.

BM25 retained all 36 positive target records and scored 100% on positive questions. It reduced
context bytes by 96.44% and lowered the mean reported prompt count to 563 tokens. Overall accuracy
was 50%, and safe abstention was 0%: for all 36 absent-combination questions, the model returned
`NOT_FOUND` even though the prompt said a partial result requires `UNKNOWN`. This is a material
failure. Retrieval preserved positive evidence but the model did not follow the partial-context
safety rule. The deterministic gate changed those 36 answers to `UNKNOWN`, raising gated accuracy
and gated correct abstention to 100% on this dataset. It did not change any positive answer. Do not
describe BM25 or the gate as a safe drop-in replacement for full context: the gate only blocks one
explicit absence claim and does not verify other model output.

The paired source-group bootstrap found that raw exceeded BM25 by 37.5 percentage points in overall
accuracy (95% interval: 29.2 to 44.4), while BM25 exceeded raw by 22.2 points on positive-query
accuracy (95% interval: 11.1 to 36.1). Raw exceeded BM25 by 97.2 points on safe abstention (95%
interval: 91.7 to 100). These results describe one model and one generated benchmark. They show a
useful tradeoff and a failed safety behavior; they do not establish general performance. After the
gate, BM25 exceeded raw by 12.5 points in overall accuracy (95% interval: 5.6 to 20.8). Gated
abstention was 2.8 points higher (95% interval: 0 to 8.3). This measures only the explicit
`NOT_FOUND` override described above.

### Marlin 4B replication

The same held-out data and inference settings were also run with
`hf.co/SimeronAI/Marlin-4B:latest`, digest
`241dbdba3e0660833e986d987d062642b77ffc0ef1d484a0666b35b4cd9fa06e`, quantization Q4_K_M,
Ollama 0.40.26, context setting 4096, output cap 64, and thinking disabled. The run used one
warm-up. Results were 31.9% overall and 30.6% on positive queries with full context. BM25 scored
100% on positive queries and 0% on correct abstention, with 50.0% overall accuracy. It reduced
input bytes by 96.44% and used a mean of 563 prompt tokens. The gate changed all 36 `NOT_FOUND`
answers on absent combinations to `UNKNOWN`; gated accuracy was 100% on this generated set.

The saved Ollama metadata labels the model family `qwen35`, while the requested model tag is the
Marlin 4B tag above. The report preserves the tag and digest and does not treat the family label as
independent confirmation of model identity.

This replication does not show that one model is generally better. The two model files and
quantizations differ, and each model-condition ran once. The group bootstrap describes
case-sampling sensitivity, not run-to-run variation. The full-output Qwen requests often met or exceeded the
configured context, while Marlin requests did not. The runner cannot determine which rows Ollama
retained after truncation. See the result table and paired intervals in
[`RESULTS.md`](../results/2027-01-01/query-retrieval/RESULTS.md).

The JSON and HTML artifacts are in `results/2027-01-01/query-retrieval/`. They contain generated
data identifiers, predictions, hashes, and measurements. They do not contain prompts or user data.

### Five-seed repeat study

A follow-up ran `bm25_top8` at temperature `0.7` with five distinct seeds for each model. Both
models had 49.2% mean overall accuracy, 98.3% mean positive-query accuracy, and 0% correct
abstention before the gate. Mean pairwise answer agreement was 98.3%. The gate raised mean accuracy
to 99.2%, but it did not correct three missed positive answers in one seed for each model. See the
[replicate protocol](REPLICATE_RUNS.md) and [saved results and run files](../results/2027-01-01/query-retrieval-replicates/RESULTS.md).

Marlin 4B is fine-tuned from Qwen 3.5 4B, so this is a comparison of related models, not independent
model families ([model card](https://huggingface.co/SimeronAI/Marlin-4B)). Each model used its
installed Ollama template and system prompt. The experiment did not normalize those settings.

## Run locally

```bash
uv run local-model-lens retrieval-generate --out artifacts/retrieval-data --groups-per-split 36

uv run local-model-lens retrieval-run --data artifacts/retrieval-data --condition raw \
  --model qwen3.5:4b --warmups 1 --out artifacts/retrieval-raw.json
uv run local-model-lens retrieval-run --data artifacts/retrieval-data --condition bm25_top8 \
  --model qwen3.5:4b --warmups 1 --out artifacts/retrieval-bm25.json

uv run local-model-lens retrieval-compare --data artifacts/retrieval-data \
  --first artifacts/retrieval-raw.json --second artifacts/retrieval-bm25.json \
  --json-out artifacts/retrieval-comparison.json \
  --html-out artifacts/retrieval-comparison.html

uv run local-model-lens retrieval-run --data artifacts/retrieval-data --condition raw \
  --model hf.co/SimeronAI/Marlin-4B:latest --warmups 1 --max-output-tokens 64 \
  --think-mode disabled --out artifacts/marlin-raw.json
uv run local-model-lens retrieval-run --data artifacts/retrieval-data --condition bm25_top8 \
  --model hf.co/SimeronAI/Marlin-4B:latest --warmups 1 --max-output-tokens 64 \
  --think-mode disabled --out artifacts/marlin-bm25.json
uv run local-model-lens retrieval-compare --data artifacts/retrieval-data \
  --first artifacts/marlin-raw.json --second artifacts/marlin-bm25.json \
  --json-out artifacts/marlin-comparison.json --html-out artifacts/marlin-comparison.html
```

The model calls go only to a loopback Ollama endpoint. The offline fixture checks the pipeline. It
does not provide model evidence.

## Limits

- Generated incidents do not represent arbitrary tool output or production logs.
- Query terms use the same service, region, and category labels as the records. The study tests
  lexical retrieval, not paraphrase handling, embedding search, query expansion, or broad semantic
  search.
- `UNKNOWN` is required when a partial result does not contain a match. The retriever does not
  provide a complete negative-search certificate.
- The baseline raw-versus-BM25 comparisons use one run per model-condition. The separate repeat
  study uses five seeds per model for BM25. The two models share a Qwen 3.5 base and keep their
  installed Ollama settings. These results do not establish general model quality or production
  performance.
