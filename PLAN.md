# LocalModelLens plan

## Purpose

LocalModelLens is a local, reproducible benchmark for the quality and serving cost of small language models. The first study compares a base model with a recent silent-reasoning model on controlled graph-path tasks. It varies chain depth and connected dead-end branch count, then pairs each answerable query with a missing-step query. It measures correctness, abstention, token use, latency, and reported runtime memory. It does not claim to reproduce a model paper or generalize to private or real-world data.

## Why this project

The recent Marlin release combines a recurrent KV-memory method with open-weight models and publishes raw benchmark outputs. Its claims create a useful evaluation question: under a matched local workload, does a smaller model preserve answer quality while reducing visible output and serving time? Existing portfolio work covers trace regression, chart evaluation, causal analysis, and data agents. It does not provide a privacy-preserving, paired local-model comparison with controlled evidence tasks and uncertainty.

## First release: complete local study

1. Generate a versioned, deterministic dataset of synthetic directed graphs. Each group has one answerable path query and one missing-step query. The protocol crosses chain depths 2, 3, 4, and 6 with 0, 1, 3, and 7 connected dead-end branches. Each branch shares the start node and relation sequence prefix, then stops before the final relation. Use 80 independent groups per split by default, with disjoint entity pools and balanced difficulty cells. Keep gold paths outside model input files.
2. Run named models through a local Ollama server only. Require a loopback URL, bounded request and response sizes, a fixed prompt and decode configuration, explicit model names, an explicit warm-up count, and a recorded thinking mode. Do not follow redirects or send traces, prompts, answers, or thinking traces to remote hosts.
3. Record immutable model digests, Ollama version, dataset hash, protocol version, decode settings, prompt hash, response validity, token counts, inference duration, and available memory metadata. Save only the bounded structured answer, not the full response or thinking trace.
4. Score exact normalized answers, correct abstentions, invalid output, coverage, and accuracy. Report paired model differences for overall accuracy, answerable accuracy, and correct abstention rate with deterministic source-group bootstrap intervals. Keep latency and token results separate from quality.
5. Compare only complete runs over the same dataset digest, cases, thinking mode, context length, and output cap. Show model quantization, runtime, and hardware differences as compatibility limits. Do not infer causality from unmatched measurements.
6. Produce JSON and a standalone HTML report with per-slice counts, uncertainty, all exclusions, and interpretation limits.
7. Keep a fixture backend for offline tests. Label its output as pipeline evidence, never model evidence. Add an optional local integration check that skips when Ollama or the selected models are absent.

## Acceptance checks

- Dataset generation is deterministic. Every answerable query has exactly one validated full path at its declared depth, even when several branches share the start. Its paired query adds exactly one absent relation. Development and evaluation entity IDs do not overlap.
- Model inputs contain no gold answer or support path. Shuffling facts does not change labels.
- The runner rejects remote hosts, URL credentials, query strings, fragments, redirects, oversized input and output, malformed JSON, duplicate IDs, invalid limits, and incomplete runs.
- A model failure remains visible as a failed or invalid case. The runner does not retry failed requests or count them as correct.
- Bootstrap resampling keeps all observations from a source group together, uses a recorded seed, and returns a null interval when the sample is too small.
- Comparison reports show group-bootstrap intervals for overall accuracy, answerable accuracy, and correct abstention rate. Each measure uses the same paired source groups and resampling seed.
- Reports escape model and runtime metadata, use a restrictive content-security policy, and do not contain raw responses, prompts, or thinking traces beyond synthetic task identifiers and aggregate results.
- The full test suite passes without model weights, network access, API keys, or GitHub Actions.
- A real run is performed on the user's local Ollama runtime with exact model digests and stored artifacts. Results clearly state hardware and quantization limits.

## Risks and limits

- A synthetic relation task does not measure broad reasoning, coding, factuality, or safety.
- Model-specific chat templates and hidden-reasoning controls can make a nominally paired comparison imperfect. Record those settings and label any mismatch.
- Ollama durations and memory fields are runtime-reported measurements. They are not independent hardware counters.
- A single Mac run is descriptive. It does not establish performance on other devices.
- The benchmark evaluates released model behavior. It does not reproduce training or prove that recurrent KV memory caused an observed difference.

## Execution sequence

1. Build the deterministic dataset and strict validator.
2. Build the local Ollama runner and fixture transport.
3. Build scoring, paired comparison, and static reporting.
4. Add the offline demo and focused tests for security, malformed inputs, failures, and statistics.
5. Run the complete test suite, then run the real local model comparison if both model artifacts are available.
6. Review the output artifacts and documentation, update the changelog, and publish only after a clean `main` fetch and a non-destructive Git review.
