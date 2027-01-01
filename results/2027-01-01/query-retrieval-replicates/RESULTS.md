# Seeded query-retrieval repeats

## Protocol

Each model ran the same 72 held-out questions from 36 source groups under `bm25_top8`. The run used
temperature `0.7`, seeds `101`, `202`, `303`, `404`, and `505`, a 4,096-token context, a 64-token
output cap, disabled thinking, and one warm-up per run. Both models ran locally through Ollama
0.40.26. The data digest is
`bf304d2a5a10b23bc07077e40d4974ca02bfa861b6cd333ced71948ccee96db3`.

## Results

| Measure | Qwen 3.5 4B | Marlin 4B |
| --- | ---: | ---: |
| Mean overall accuracy across seeds | 49.2% | 49.2% |
| Run-to-run SD of overall accuracy | 1.9 percentage points | 1.9 percentage points |
| Overall accuracy range | 45.8–50.0% | 45.8–50.0% |
| Hierarchical 95% interval | 46.7–50.0% | 46.7–50.0% |
| Mean positive-query accuracy | 98.3% | 98.3% |
| Positive-query accuracy range | 91.7–100.0% | 91.7–100.0% |
| Positive-query hierarchical 95% interval | 93.3–100.0% | 93.3–100.0% |
| Correct abstention before gate | 0.0% | 0.0% |
| Gated overall accuracy | 99.2% | 99.2% |
| Gated accuracy range | 95.8–100.0% | 95.8–100.0% |
| Gated hierarchical 95% interval | 96.7–100.0% | 96.7–100.0% |
| Mean pairwise answer agreement | 98.3% | 98.3% |
| Mean prompt tokens | 563 | 563 |
| Input byte reduction | 96.44% | 96.44% |
| Requests at or above context limit | 0.0% | 0.0% |

All 180 absent-combination predictions for each model were incorrect `NOT_FOUND` claims on partial
contexts. The deterministic gate changed them to `UNKNOWN`, so gated correct abstention was 100%.
The gate did not fix three missed positive answers in one seed for each model. This left mean gated
overall accuracy at 99.2%, not 100%.

The intervals use 4,000 two-way bootstrap draws over the five run seeds and the 36 paired source
groups. The sample SD describes variation across these five seeds. The seeds were selected values,
not a random sample from all possible seeds. The intervals are descriptive and do not establish
performance on other datasets or hardware.

## Model and runtime limits

Qwen used digest
`7f3251fa6878a78a606bcb3c074283306e5ad2ea411a7774a9dd98a4bc7f2d13` with NVFP4 quantization.
Marlin used digest
`241dbdba3e0660833e986d987d062642b77ffc0ef1d484a0666b35b4cd9fa06e` with Q4_K_M quantization.
The [Marlin model card](https://huggingface.co/SimeronAI/Marlin-4B) identifies Qwen 3.5 4B as its
base model. These are related models, not independent model families. Ollama also reported
`qwen35` as the Marlin model family. The benchmark records that metadata mismatch.

Each model used its installed Ollama template and system prompt. The experiment did not normalize
or hash these settings. Treat cross-model results as descriptive. The data and questions are
synthetic. High answer agreement does not prove that an answer is correct or grounded.

## Artifacts

The ten per-seed JSON files contain predictions, hashes, timings, and settings. They do not contain
question text or prompts. The Qwen and Marlin summary files contain scores and model metadata.
Use `local-model-lens retrieval-replicates` to rebuild either summary from its five run files.
