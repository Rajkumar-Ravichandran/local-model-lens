# Repeated seeded retrieval runs

`retrieval-run` accepts an explicit sampling temperature and model seed. The default remains
temperature `0.0` and seed `20270101`. Each run records both values. `retrieval-compare` requires
matching values so a retrieval-condition comparison does not mix inference settings.

Use repeated runs when you need to measure answer stability under sampling. Keep the model digest,
dataset, split, condition, temperature, context limit, output limit, and thinking setting fixed.
Vary only the seed. Use at least two seeds; five or more gives a more useful description of
run-to-run variation.

```bash
uv run local-model-lens retrieval-generate --out artifacts/retrieval-data --groups-per-split 36

uv run local-model-lens retrieval-run --data artifacts/retrieval-data \
  --condition bm25_top8 --model qwen3.5:4b --temperature 0.7 --seed 101 \
  --max-output-tokens 64 --think-mode disabled --out artifacts/run-101.json
uv run local-model-lens retrieval-run --data artifacts/retrieval-data \
  --condition bm25_top8 --model qwen3.5:4b --temperature 0.7 --seed 202 \
  --max-output-tokens 64 --think-mode disabled --out artifacts/run-202.json

uv run local-model-lens retrieval-replicates --data artifacts/retrieval-data \
  --run artifacts/run-101.json --run artifacts/run-202.json \
  --out artifacts/replicate-summary.json
```

The summary reports per-run means and sample standard deviations for overall accuracy, positive
accuracy, correct abstention, and gated metrics. It also reports prompt-token and context-reduction
variation, plus normalized answer agreement for every pair of runs. The 95% interval uses a
two-way percentile bootstrap: it resamples model seeds and paired source groups. The bootstrap
seed and draw count are saved in the report.

See the [five-seed Qwen and Marlin study](../results/2027-01-01/query-retrieval-replicates/RESULTS.md)
for saved run files and measured results.

Run outputs stay local. The runner sends requests only to a loopback Ollama endpoint. The summary
contains scores, run settings, and model digests; it does not copy prompts or response text.

## Limits

- The interval describes only the selected model digest, runtime, temperature, seeds, and generated
  dataset. It does not establish performance on other data, devices, or runtime versions.
- This benchmark uses synthetic incidents and a narrow set of answer labels. Agreement does not
  prove that answers are correct or grounded.
- A different seed does not guarantee a different output, especially at temperature zero.
- The interval uses a small number of sampled runs and source groups. Keep the raw run files with
  the summary so reviewers can inspect every replicate.
