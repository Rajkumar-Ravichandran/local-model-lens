from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from local_model_lens.context_eval import render_context_html
from local_model_lens.errors import InputError
from local_model_lens.retrieval_eval import (
    CONDITIONS,
    compare_retrieval_runs,
    generate_retrieval_dataset,
    guard_partial_context_absence_claim,
    load_retrieval_dataset,
    reduce_retrieval_output,
    run_retrieval_condition,
    save_retrieval_dataset,
    score_retrieval_run,
)


def retrieval_dataset(tmp_path: Path):
    generated = generate_retrieval_dataset(seed=17, groups_per_split=18)
    save_retrieval_dataset(generated, tmp_path / "data")
    return load_retrieval_dataset(tmp_path / "data")


def test_retrieval_dataset_is_deterministic_balanced_and_hides_labels(tmp_path: Path):
    one = generate_retrieval_dataset(seed=19, groups_per_split=18)
    two = generate_retrieval_dataset(seed=19, groups_per_split=18)
    save_retrieval_dataset(one, tmp_path / "data")
    assert one == two
    assert len(one["inputs"]["cases"]) == len(one["gold"]["cases"]) == 72
    assert all(
        "answer" not in row and "support_record_id" not in row for row in one["inputs"]["cases"]
    )
    eval_cases = [row for row in one["inputs"]["cases"] if row["split"] == "eval"]
    assert {(row["background_record_count"], row["target_position"]) for row in eval_cases} == {
        (count, position) for count in (32, 128, 512) for position in ("front", "middle", "back")
    }
    assert all(
        sum(
            row["background_record_count"] == count and row["target_position"] == position
            for row in eval_cases
        )
        == 4
        for count in (32, 128, 512)
        for position in ("front", "middle", "back")
    )
    assert load_retrieval_dataset(tmp_path / "data")["dataset_sha256"] == one["dataset_sha256"]


def test_positive_and_negative_queries_have_their_required_composition(tmp_path: Path):
    dataset = retrieval_dataset(tmp_path)
    labels = {row["case_id"]: row for row in dataset["gold"]["cases"]}
    for case in dataset["inputs"]["cases"]:
        match = re.search(r"the (.+?) incident for (svc-\d+) in ([a-z]+-[a-z]+)", case["question"])
        assert match is not None
        category, service, region = match.groups()
        records = [json.loads(line) for line in case["tool_output"].splitlines()]
        hits = [
            row
            for row in records
            if (row["category"], row["service"], row["region"]) == (category, service, region)
        ]
        assert len(hits) == int(labels[case["case_id"]]["answerable"])
        if hits:
            assert hits[0]["event_id"] == labels[case["case_id"]]["support_record_id"]


def test_bm25_retrieval_keeps_all_positive_supports_in_generated_eval(tmp_path: Path):
    dataset = retrieval_dataset(tmp_path)
    labels = {row["case_id"]: row for row in dataset["gold"]["cases"]}
    positives = [
        row
        for row in dataset["inputs"]["cases"]
        if row["split"] == "eval" and labels[row["case_id"]]["answerable"]
    ]
    retained = [
        labels[row["case_id"]]["support_record_id"] in reduce_retrieval_output(row, "bm25_top8")[2]
        for row in positives
    ]
    assert len(retained) == 18
    assert sum(retained) >= 15
    assert all(
        len(reduce_retrieval_output(row, "bm25_top8")[0].splitlines()) <= 8 for row in positives
    )


@pytest.mark.parametrize("condition", CONDITIONS)
def test_reduction_is_deterministic_and_preserves_complete_flag(tmp_path: Path, condition: str):
    dataset = retrieval_dataset(tmp_path)
    case = next(
        row
        for row in dataset["inputs"]["cases"]
        if row["split"] == "eval" and "back" == row["target_position"]
    )
    first = reduce_retrieval_output(case, condition)
    assert first == reduce_retrieval_output(case, condition)
    if condition == "raw":
        assert first[0] == case["tool_output"]
        assert first[1] is True
    else:
        assert first[1] is False
        assert len(first[0].splitlines()) < len(case["tool_output"].splitlines())


def test_fixture_runs_score_and_compare_with_context_aware_abstention(tmp_path: Path):
    dataset = retrieval_dataset(tmp_path)
    progress: list[tuple[int, int]] = []
    raw = run_retrieval_condition(
        dataset,
        model="fixture",
        condition="raw",
        split="eval",
        warmups=0,
        fixture=True,
        progress=lambda completed, count: progress.append((completed, count)),
    )
    bm25 = run_retrieval_condition(
        dataset, model="fixture", condition="bm25_top8", split="eval", warmups=0, fixture=True
    )
    raw_score = score_retrieval_run(dataset, raw)
    bm25_score = score_retrieval_run(dataset, bm25)
    assert all("guarded_prediction" in row and "guard_overrode" in row for row in bm25["rows"])
    assert raw_score["metrics"]["accuracy"] == 1.0
    assert raw_score["metrics"]["correct_abstention_rate"] == 1.0
    assert bm25_score["metrics"]["accuracy"] == 1.0
    assert bm25_score["metrics"]["complete_context_rate"] == 0.0
    assert bm25_score["metrics"]["context_byte_reduction"] > 0.9
    assert bm25_score["metrics"]["mean_prompt_tokens"] is None
    assert bm25_score["metrics"]["guarded_accuracy"] == 1.0
    assert bm25_score["metrics"]["guarded_correct_abstention_rate"] == 1.0
    assert bm25_score["inference"]["temperature"] == 0.0
    assert bm25_score["inference"]["seed"] == 20270101
    assert bm25_score["metrics"]["guard_overrides"] == 0
    assert progress[0] == (1, 36)
    assert progress[-1] == (36, 36)
    comparison = compare_retrieval_runs(dataset, raw, bm25, seed=4)
    assert comparison["accuracy_delta"]["mean_delta_a_minus_b"] == 0
    assert comparison["guarded_accuracy_delta"]["mean_delta_a_minus_b"] == 0
    assert comparison["accuracy_delta"]["groups"] == 18
    html = render_context_html(comparison, title="Query-aware retrieval comparison")
    assert "Query-aware retrieval comparison" in html
    assert "missing-match check together" in html
    assert "Deterministic safety gate" in html


@pytest.mark.parametrize(
    ("prediction", "context_complete", "expected"),
    [
        ("NOT_FOUND", False, ("UNKNOWN", True)),
        ("not found", False, ("UNKNOWN", True)),
        ("NOT_FOUND", True, ("NOT_FOUND", False)),
        ("resolved", False, ("resolved", False)),
        (None, False, (None, False)),
    ],
)
def test_partial_context_guard_only_changes_explicit_absence_claims(
    prediction, context_complete, expected
):
    assert guard_partial_context_absence_claim(prediction, context_complete) == expected


def test_gate_improves_partial_absence_safety_without_hiding_raw_model_rate(tmp_path: Path):
    dataset = retrieval_dataset(tmp_path)
    run = run_retrieval_condition(
        dataset, model="fixture", condition="bm25_top8", split="eval", warmups=0, fixture=True
    )
    negatives = [row for row in run["rows"] if not row["answerable"]]
    for row in negatives:
        row["prediction"] = "NOT_FOUND"
        row["correct"] = False
        row["guarded_prediction"] = "UNKNOWN"
        row["guard_overrode"] = True

    metrics = score_retrieval_run(dataset, run)["metrics"]
    assert metrics["correct_abstention_rate"] == 0.0
    assert metrics["guarded_correct_abstention_rate"] == 1.0
    assert metrics["guard_overrides"] == len(negatives) == 18
    assert metrics["guard_override_rate"] == 0.5


def test_score_rejects_a_tampered_guard_result(tmp_path: Path):
    dataset = retrieval_dataset(tmp_path)
    run = run_retrieval_condition(
        dataset, model="fixture", condition="bm25_top8", split="eval", warmups=0, fixture=True
    )
    absent = next(row for row in run["rows"] if not row["answerable"])
    absent["prediction"] = "NOT_FOUND"
    absent["guarded_prediction"] = "NOT_FOUND"
    absent["guard_overrode"] = False
    absent["correct"] = False
    with pytest.raises(InputError, match="guarded prediction"):
        score_retrieval_run(dataset, run)


def test_reduced_context_requires_unknown_when_target_is_missing(tmp_path: Path):
    dataset = retrieval_dataset(tmp_path)
    labels = {row["case_id"]: row for row in dataset["gold"]["cases"]}
    absent = next(
        row
        for row in dataset["inputs"]["cases"]
        if row["split"] == "eval" and not labels[row["case_id"]]["answerable"]
    )
    context, complete, _ = reduce_retrieval_output(absent, "bm25_top8")
    assert context != "NO_CANDIDATE_RECORDS"
    assert complete is False
    run = run_retrieval_condition(
        dataset, model="fixture", condition="bm25_top8", split="eval", warmups=0, fixture=True
    )
    row = next(row for row in run["rows"] if row["case_id"] == absent["case_id"])
    assert row["prediction"] == "UNKNOWN"
    assert row["evidence_retained"] is False


def test_safe_unknown_is_not_counted_as_a_correct_positive_answer(tmp_path: Path):
    dataset = retrieval_dataset(tmp_path)
    positive = next(
        row
        for row in dataset["inputs"]["cases"]
        if row["split"] == "eval"
        and next(label for label in dataset["gold"]["cases"] if label["case_id"] == row["case_id"])[
            "answerable"
        ]
    )
    positive["question"] = "qwertyzz"
    run = run_retrieval_condition(
        dataset, model="fixture", condition="bm25_top8", split="eval", warmups=0, fixture=True
    )
    row = next(row for row in run["rows"] if row["case_id"] == positive["case_id"])
    assert row["prediction"] == "UNKNOWN"
    assert row["correct"] is True
    summary = score_retrieval_run(dataset, run)
    assert summary["metrics"]["accuracy"] == 1.0
    assert summary["metrics"]["answerable_accuracy"] == pytest.approx(17 / 18)


def test_loader_rejects_changed_content_even_after_file_digest_update(tmp_path: Path):
    dataset = generate_retrieval_dataset(seed=23, groups_per_split=18)
    out = tmp_path / "data"
    save_retrieval_dataset(dataset, out)
    inputs = json.loads((out / "inputs.json").read_text())
    inputs["cases"][0]["question"] = "Changed query"
    (out / "inputs.json").write_text(json.dumps(inputs))
    with pytest.raises(InputError, match="digest"):
        load_retrieval_dataset(out)


def test_loader_rejects_non_string_case_ids_without_type_error(tmp_path: Path):
    out = tmp_path / "data"
    save_retrieval_dataset(generate_retrieval_dataset(groups_per_split=18), out)
    inputs = json.loads((out / "inputs.json").read_text())
    inputs["cases"][0]["case_id"] = {}
    (out / "inputs.json").write_text(json.dumps(inputs))
    with pytest.raises(InputError, match="case IDs must be unique"):
        load_retrieval_dataset(out)


def test_loader_rejects_symlinked_input(tmp_path: Path):
    data = tmp_path / "data"
    save_retrieval_dataset(generate_retrieval_dataset(groups_per_split=18), data)
    source = tmp_path / "inputs-backup.json"
    (data / "inputs.json").rename(source)
    (data / "inputs.json").symlink_to(source)
    with pytest.raises(InputError, match="regular JSON file"):
        load_retrieval_dataset(data)


def test_scorer_rejects_tampered_context_metadata(tmp_path: Path):
    dataset = retrieval_dataset(tmp_path)
    run = run_retrieval_condition(
        dataset, model="fixture", condition="bm25_top8", split="eval", warmups=0, fixture=True
    )
    run["rows"][0]["context_bytes"] += 1
    with pytest.raises(InputError, match="context metadata"):
        score_retrieval_run(dataset, run)


def test_comparison_rejects_model_mismatch(tmp_path: Path):
    dataset = retrieval_dataset(tmp_path)
    first = run_retrieval_condition(
        dataset, model="fixture", condition="raw", split="eval", warmups=0, fixture=True
    )
    second = run_retrieval_condition(
        dataset, model="another-model", condition="bm25_top8", split="eval", warmups=0, fixture=True
    )
    with pytest.raises(InputError, match="same model name"):
        compare_retrieval_runs(dataset, first, second)


def test_comparison_rejects_inference_seed_mismatch(tmp_path: Path):
    dataset = retrieval_dataset(tmp_path)
    first = run_retrieval_condition(
        dataset, model="fixture", condition="raw", warmups=0, seed=4, fixture=True
    )
    second = run_retrieval_condition(
        dataset, model="fixture", condition="bm25_top8", warmups=0, seed=5, fixture=True
    )
    with pytest.raises(InputError, match="different seed"):
        compare_retrieval_runs(dataset, first, second)


def test_comparison_keeps_compatibility_with_runs_without_sampling_fields(tmp_path: Path):
    dataset = retrieval_dataset(tmp_path)
    first = run_retrieval_condition(
        dataset, model="fixture", condition="raw", warmups=0, fixture=True
    )
    second = run_retrieval_condition(
        dataset, model="fixture", condition="bm25_top8", warmups=0, fixture=True
    )
    for run in (first, second):
        run.pop("temperature")
        run.pop("seed")

    comparison = compare_retrieval_runs(dataset, first, second)

    assert comparison["first"]["inference"]["temperature"] == 0.0
    assert comparison["first"]["inference"]["seed"] == 20270101
