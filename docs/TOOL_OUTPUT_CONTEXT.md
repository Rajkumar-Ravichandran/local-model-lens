# Structured tool-output context study

## Question

When an agent receives a large structured tool result, does reducing that result preserve the model's answer quality? How much context does each method remove, and does the location of the needed record change the result?

This study responds to interest in local tool-output processing, including the approach in [Context Mode](https://github.com/mksglu/context-mode). It does not copy its code or evaluate its product. It evaluates only generated JSONL lookup tasks with a local model.

## Dataset and split

The generator creates disjoint development and held-out evaluation groups. Each group has one known `request_id` and two questions:

- Return the status for the known ID.
- Return `NOT_FOUND` for an ID absent from the output.

The design crosses 32, 128, and 512 background records plus one target record with target locations at the front, middle, and back. The default quick dataset has 18 groups per split, with two groups per size-position cell. The full published run uses 36 groups per split, with four groups per cell. Each group has a supported and an absent-ID case. Inputs and gold labels are separate files. The input file has no answer or support-record field. The loader checks the file digest and regenerates the deterministic protocol to reject changed content.

## Conditions

| Condition | Rule | Main limitation |
| --- | --- | --- |
| `raw` | Supply all JSONL records. | Uses the largest context. |
| `head_25pct` | Supply the first ceiling of one quarter of records. | Can miss evidence later in the output. |
| `tail_25pct` | Supply the last ceiling of one quarter of records. | Can miss evidence earlier in the output. |
| `exact_key` | Parse JSONL and supply records whose `request_id` equals the query key. If none match, supply a no-match marker. | Requires known structured output and an exact key. It is not semantic search. |

The two truncation baselines use whole records. They retain enough context to remain valid JSONL. The extractive condition uses only the question key and a fixed schema field. It does not access the gold file or derive a key from the answer.

## Run and comparison

`context-run` runs one condition. Run all conditions with the same model digest, split, thinking setting, output limit, and context length. `context-compare` rejects mismatched model digests or inference settings. It pairs cases by source group and reports percentile bootstrap intervals for overall accuracy, answerable accuracy, and correct abstention rate. The default 18 groups per split is a shorter local run. Use `--groups-per-split 36` for four groups in every size-position cell.

The report includes:

- Overall and answerable accuracy, and correct abstention rate.
- Whether needed evidence was present in each supplied context. For an absent-ID case, only the full output or exact-key extractor provides evidence of absence.
- Mean tool-output bytes, mean supplied-context bytes, byte reduction, and Ollama-reported prompt-token counts.
- The share of calls whose Ollama-reported prompt token count meets or exceeds the configured context limit. A saturated call may not mean Ollama retained every supplied record.
- Accuracy and evidence retention by record count and target position.
- The exact local model digest and compatibility limits.

Prompt token counts come from Ollama. Byte reduction is not a token reduction estimate. Both are reported separately. The saturation measure is a diagnostic; the runner does not inspect which input records Ollama retained after it applied its context limit.

## Security and privacy

The task data is generated locally. The runner accepts only loopback HTTP endpoints through the shared Ollama client. It does not follow redirects or retry failed calls. It stores response hashes and parsed answer fields, not full model text. Do not add real logs or private records to this dataset.

## Interpretation limits

- The data contains synthetic JSONL, not arbitrary terminal output, traces, source files, or prose.
- The exact-key extractor is intentionally narrow and can not establish the value of semantic compression.
- Head and tail truncation are simple baselines. They do not represent an optimized compressor.
- The fixture mode is a pipeline check, not model evidence.
- A local model result describes this dataset, model digest, quantization, runtime, and device. It does not establish general model quality or production performance.
- Evidence retention measures whether the required record or explicit no-match result is present. It does not prove that a model used that evidence correctly.
