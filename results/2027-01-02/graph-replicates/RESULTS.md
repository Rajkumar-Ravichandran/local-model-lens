# Graph benchmark repeat study

## Scope

This study repeats the 160-case held-out graph benchmark on the same Mac and Ollama runtime. Each model uses its saved 2027-01-01 run plus runs with seeds 11 and 22. All runs use temperature 0, a 4,096-token context, a 128-token output cap, two warm-ups, and disabled returned thinking. The dataset and model digests match within each model.

The interval is a two-way percentile bootstrap over the three seeds and 80 paired source groups. It describes variation in this local benchmark. It does not establish broad model quality or performance on other devices.

## Results

| Model | Mean accuracy | 95% hierarchical interval | Run range | Answerable accuracy | Correct abstention | Mean generated tokens/s | Pairwise answer agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3.5 4B | 96.04% | 93.13–98.75% | 95.63–96.25% | 98.33% | 93.75% | 31.42 | 99.58% |
| Marlin 4B | 90.63% | 86.25–94.38% | 90.63–90.63% | 100.00% | 81.25% | 43.25 | 100.00% |

Each model ran three seeds over 160 cases. Accuracy is the mean across runs. The intervals also resample paired source groups. Pairwise agreement compares normalized answers, including distinct categories for parse errors and missing answers.

## Interpretation

Qwen had higher total accuracy and correct abstention in these runs. Marlin had higher measured token throughput. Qwen varied by 0.63 percentage points in accuracy across seeds; Marlin accuracy did not vary across these three seeds. The confidence intervals include source-group variation and do not show that the model rankings generalize beyond this dataset.

The models use different quantizations. This study does not isolate model architecture. Client timing and token throughput come from the local runtime; they are not independent hardware measurements. Three seeds provide limited evidence about run-to-run variation.

## Artifacts

- `qwen-replicates.json` and `marlin-replicates.json`: summaries with intervals and run-level metrics.
- `qwen-seed-11.json`, `qwen-seed-22.json`, `marlin-seed-11.json`, and `marlin-seed-22.json`: new bounded run records.
- The seed `20270101` runs are the original files under `results/2027-01-01/`.
