# Query-aware retrieval results

## Run setup

- Split: 72 held-out questions in 36 paired source groups.
- Model: Qwen 3.5 4B, digest `7f3251fa6878a78a606bcb3c074283306e5ad2ea411a7774a9dd98a4bc7f2d13`.
- Runtime: Ollama 0.40.26, context setting 4,096, output cap 64, thinking disabled.
- Dataset digest: `bf304d2a5a10b23bc07077e40d4974ca02bfa861b6cd333ced71948ccee96db3`.

## Metrics

| Measure | Full output | BM25 top 8 |
| --- | ---: | ---: |
| Overall context-policy accuracy | 87.5% | 50.0% |
| Positive-query accuracy | 77.8% | 100.0% |
| Correct abstention on absent combinations | 97.2% | 0.0% |
| Accuracy after deterministic safety gate | 87.5% | 100.0% |
| Correct abstention after deterministic safety gate | 97.2% | 100.0% |
| Explicit absence claims changed to `UNKNOWN` | 0 | 36 |
| Positive target evidence retained | 100.0% | 100.0% |
| Mean input bytes | 40,289 | 1,432 |
| Input byte reduction | 0.0% | 96.44% |
| Mean Ollama prompt tokens | 13,033 | 563 |
| Requests at or above configured context | 66.7% | 0.0% |

For all 36 absent-combination questions in the BM25 condition, the model returned `NOT_FOUND`.
The prompt required `UNKNOWN` because a partial context cannot prove absence. This is a clear safety
failure. The retrieval baseline retained every positive target in this generated benchmark, but it
is not safe as a replacement for full context without a reliable abstention control. A deterministic
gate changed those 36 explicit absence claims to `UNKNOWN`; it did not change positive answers.

The gate does not verify a positive status against its evidence. It does not block other unsupported
claims, and it cannot identify which rows Ollama retained when full prompts exceed its context.
Gated accuracy measures only the added rule in this generated benchmark. It is not a general safety
guarantee.

Paired source-group bootstrap results (raw minus BM25):

- Overall accuracy: +37.5 percentage points (95% interval: +29.2 to +44.4).
- Positive-query accuracy: -22.2 points (95% interval: -36.1 to -11.1).
- Correct abstention: +97.2 points (95% interval: +91.7 to +100.0).

After the deterministic gate, BM25 exceeded full output by 12.5 points in overall accuracy
(95% interval: 5.6 to 20.8). Gated abstention was 2.8 points higher (95% interval: 0 to 8.3).
These intervals measure this paired synthetic benchmark only.

Full condition records, generated inputs and gold labels, comparison JSON, and standalone HTML are
in this directory. The inputs are synthetic. The JSON records include answer text, IDs, hashes, and
measurements, but no user prompts or private data. The full-output run has a mean prompt size above
the configured context. Ollama may truncate these requests, and the runner cannot identify which
rows the model retained. Treat these values as one descriptive run, not a general model claim.

## Marlin 4B replication

Marlin used the same 72 held-out questions, dataset digest, context setting, output cap, and disabled
thinking mode. It used one warm-up and ran locally through Ollama 0.40.26. Its model digest is
`241dbdba3e0660833e986d987d062642b77ffc0ef1d484a0663b35b4cd9fa06e`; its quantization is Q4_K_M.

Ollama metadata labels the model family `qwen35` despite the Marlin model tag. The tag and digest
are recorded; the family label is not independent confirmation of model identity.

| Measure | Full output | BM25 top 8 | BM25 after gate |
| --- | ---: | ---: | ---: |
| Overall context-policy accuracy | 31.9% | 50.0% | 100.0% |
| Positive-query accuracy | 30.6% | 100.0% | 100.0% |
| Correct abstention on absent combinations | 33.3% | 0.0% | 100.0% |
| Mean Ollama prompt tokens | 1,984 | 563 | 563 |
| Input byte reduction | 0.0% | 96.44% | 96.44% |
| Requests at or above configured context | 0.0% | 0.0% | 0.0% |

Marlin improved with BM25 on positive questions, but it returned `NOT_FOUND` for all 36 absent
questions in the partial context. The deterministic gate changed those claims to `UNKNOWN`. This
raised overall accuracy from 50.0% to 100.0% on this generated set. The gate does not establish that
other answers are supported.

Paired source-group bootstrap results (raw minus BM25, 4,000 draws, 36 groups):

- Overall accuracy: -18.1 percentage points (95% interval: -33.3 to -2.8).
- Positive-query accuracy: -69.4 points (95% interval: -83.3 to -52.8).
- Correct abstention: +33.3 points (95% interval: +19.4 to +50.0).
- Gated overall accuracy: -68.1 points (95% interval: -83.3 to -52.8).

The Qwen and Marlin raw-context results differ. Qwen had 66.7% of requests at or above its configured
context, while Marlin had none. Marlin still had lower raw accuracy in this one run. The models use
different model files and quantizations. These results do not isolate the cause. Each model ran once;
the bootstrap measures case-sampling sensitivity, not run-to-run variation.

The Marlin run records and standalone report are `marlin-raw-run.json`, `marlin-bm25-run.json`,
`marlin-comparison.json`, and `marlin-comparison.html` in this directory.
