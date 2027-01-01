# Structured tool-output context results

## Question

Can query-key extraction reduce structured tool output while keeping local model answers correct? How do simple head and tail truncation compare when the target record moves through the output?

## Protocol

- Dataset digest: `a707fe23efc7e33e9782bcaf4871f9495d81b6b6934527ed4a9f78f91ec8a08b`
- Held-out sample: 36 paired source groups, 72 questions
- Slices: 32, 128, or 512 background rows plus one target row; target at front, middle, or back
- Model: Qwen 3.5 4B; digest `7f3251fa6878a78a606bcb3c074283306e5ad2ea411a7774a9dd98a4bc7f2d13`; NVFP4
- Runtime: Ollama 0.40.26 on macOS 27.3.1 arm64
- Inference: 4,096-token context, 64-token output cap, thinking disabled, one warm-up for each condition
- Comparison: 4,000 paired source-group bootstrap draws, seed 42

The positive case asks for the status of one request ID. Its paired negative case asks for an ID absent from the output. The exact-key condition parses the declared `request_id` field and does not inspect gold labels.

## Results

| Condition | Accuracy | Supported lookup | Correct abstention | Evidence retained | Mean context bytes | Mean prompt tokens | Context count ≥ 4,096 | Bytes removed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full output | 100.0% | 100.0% | 100.0% | 100.0% | 22,095.9 | 9,232.9 | 66.7% | 0.0% |
| First quarter | 68.1% | 36.1% | 100.0% | 16.7% | 5,595.8 | 2,392.4 | 33.3% | 74.7% |
| Last quarter | 70.8% | 41.7% | 100.0% | 16.7% | 5,596.5 | 2,393.6 | 33.3% | 74.7% |
| Exact-key extraction | 100.0% | 100.0% | 100.0% | 100.0% | 59.8 | 93.7 | 0.0% | 99.73% |

Full output minus first-quarter accuracy was **31.9 percentage points** (95% paired interval 23.6 to 40.3). Full output minus last-quarter accuracy was **29.2 points** (20.8 to 37.5). Full output and exact-key extraction had no observed difference in this sample (0.0 points; interval 0.0 to 0.0).

The head and tail conditions kept the correct abstention rate at 100% because the model returned `NOT_FOUND` when the requested row was absent from the supplied truncated context. The evidence-retention measure marks those negative cases as unsupported: a truncated portion cannot establish that the complete output had no matching ID. This separates answer correctness from evidence availability.

The configured context size was 4,096 tokens. Ollama reported prompt counts above that value for some full-output cases. The saturation figure is a diagnostic. This study does not identify which input records Ollama retained after applying the context setting.

## Run time

| Condition | Recorded client wall time |
| --- | ---: |
| Full output | 1,124.3 s |
| First quarter | 378.0 s |
| Last quarter | 378.9 s |
| Exact-key extraction | 34.2 s |

These are single-run client times in one sequential session. Treat them as descriptive. Do not use them as a hardware-independent speed claim.

## Limits

- The data is generated JSONL. It does not represent arbitrary tool output or unstructured documents.
- Exact-key extraction assumes a known field and exact request ID. It is not a general semantic compressor.
- This run uses one model quantization, one Ollama version, one device, and one synthetic task.
- No observed accuracy difference does not establish statistical equivalence or generalization.
- Evidence retention means that the supplied text contains the required row or an explicit no-match result. It does not prove that the model used the evidence.

## Artifacts

- [Full output versus exact-key report](raw-vs-exact.html) and [machine-readable comparison](raw-vs-exact.json)
- [Full output versus first-quarter report](raw-vs-head.html) and [machine-readable comparison](raw-vs-head.json)
- [Full output versus last-quarter report](raw-vs-tail.html) and [machine-readable comparison](raw-vs-tail.json)
- Per-condition run records: [full](raw.json), [first quarter](head-25pct.json), [last quarter](tail-25pct.json), and [exact key](exact-key.json)

Run records save bounded answer fields, hashes, counts, and timings. They do not save full model responses or the synthetic tool outputs.
