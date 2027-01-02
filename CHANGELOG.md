# Changelog

## 2027-01-02

- Expose temperature and seed for graph benchmark runs. Add repeated-run summaries with model/runtime checks, paired source-group intervals, efficiency variation, and answer stability. Record inference settings in comparison reports.
- Repeat the held-out graph benchmark for Qwen 3.5 4B and Marlin 4B with two additional seeds each. Save per-run records, bootstrap summaries, and measured limits.

## 2027-01-01

- Add temperature and seed controls for local retrieval runs, plus a repeated-run summary with source-group and seed bootstrap intervals and answer-stability measures.
- Run five seeded BM25 repeats for Qwen 3.5 4B and Marlin 4B. Save all ten local runs and reports: 98.3% mean positive accuracy, 0% correct abstention before the gate, and 99.2% mean gated accuracy. Document that Marlin is Qwen-derived and installed model prompts were not normalized.
- Replicate the held-out query-aware retrieval study with Marlin 4B. Record measured results, a standalone comparison, paired intervals, and a limitation note that the models use different model files and each ran once.
- Add a deterministic partial-context gate for explicit `NOT_FOUND` claims. Report raw model behavior separately from gated results; on the saved Qwen run, the gate changed 36 unsafe absence claims to `UNKNOWN` and raised gated abstention from 0% to 100% for that generated set. Add paired gated metrics and update the HTML and JSON report.
- Run the 72-case held-out retrieval study with Qwen 3.5 4B. BM25 retained every positive target and cut context bytes by 96.44%, but the model returned `NOT_FOUND` for all partial-context negative cases instead of the required `UNKNOWN`; record this safety failure and the paired results with reproducible artifacts.
- Add a separate natural-language record-retrieval study with deterministic BM25, partial-context abstention rules, size-position slices, paired comparisons, and a local CLI workflow. The benchmark keeps retrieval evidence separate from model answer quality and documents that a partial search cannot prove absence.
- Add a separate paired study for structured tool-output reduction. Compare full JSONL, head and tail truncation, and exact-key extraction across output-size and target-position slices. Add digest-checked data, local model runs, paired scoring, offline tests, and CLI progress output. The 72-case Qwen run found 100% accuracy for full and exact-key contexts; exact-key extraction removed 99.73% of input bytes. Add run records and limitations.
- Start LocalModelLens with a testable plan for paired local-model evaluation, bounded Ollama access, group-aware uncertainty, privacy controls, and a real on-device study.
- Implement deterministic paired graph-path data with four path depths and four distractor levels. Validate split separation, unique paths, gold support paths, and balanced difficulty cells.
- Add loopback-only Ollama runs, offline fixtures, paired bootstrap comparisons, per-difficulty metrics, and standalone privacy-minimized HTML reports.
- A first, simpler local run showed ceiling risk. Replace it with the depth and distractor grid before publishing a model comparison. Extend tests for every slice and for question-to-graph consistency.
- Document the Ollama model setup. Hold back model results until the full local comparison is complete.
- Replace the first graph-depth protocol with connected dead-end branches after its local run showed easy slices at ceiling. The new version checks backtracking and missing paths.
- Add bounded path counting to the dataset validator. Reject questions that do not match their relation sequence, ambiguous full paths, cross-split entity reuse, and unbalanced difficulty cells.
- Add explicit thinking controls and require matched context, output-cap, and thinking settings for model comparisons. Never write Ollama thinking traces to result files.
- Reject symlinked temporary report files and malformed run records. Add tests for ambiguous-path counting and output-file safety.
- Test Qwen 3.5 4B and Marlin 4B on the same 160 held-out cases. Qwen scored 96.25% and Marlin scored 90.63%. The paired accuracy difference was 5.63 percentage points (95% source-group bootstrap interval: 1.88 to 9.38). Marlin generated tokens faster in this single local run. The models used different quantizations, so the result does not isolate Marlin's architecture.
- Verify the fixture and real-model paths. The local suite passes 32 tests; Ruff and compile checks pass. No GitHub Actions are configured.
- Add paired source-group bootstrap intervals for answerable accuracy and correct abstention rate, alongside overall accuracy. Show all three differences in JSON and HTML reports.
