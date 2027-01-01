from __future__ import annotations

import json
from pathlib import Path

import pytest

from local_model_lens.context_eval import (
    CONDITIONS,
    compare_context_runs,
    generate_context_dataset,
    load_context_dataset,
    reduce_tool_output,
    render_context_html,
    run_context_condition,
    save_context_dataset,
    score_context_run,
)
from local_model_lens.errors import InputError


def context_dataset(tmp_path: Path):
    generated = generate_context_dataset(seed=17, groups_per_split=18)
    save_context_dataset(generated, tmp_path / "data")
    return load_context_dataset(tmp_path / "data")


def test_context_dataset_is_deterministic_balanced_and_hides_labels(tmp_path: Path):
    one = generate_context_dataset(seed=19, groups_per_split=18)
    two = generate_context_dataset(seed=19, groups_per_split=18)
    save_context_dataset(one, tmp_path / "data")
    assert one == two
    assert len(one["inputs"]["cases"]) == 72
    assert len(one["gold"]["cases"]) == 72
    assert all(
        "answer" not in row and "support_record_id" not in row for row in one["inputs"]["cases"]
    )
    assert all(
        len(row["tool_output"].splitlines()) == row["record_count"] + 1
        for row in one["inputs"]["cases"]
    )
    cells = {
        (row["record_count"], row["target_position"])
        for row in one["inputs"]["cases"]
        if row["split"] == "eval"
    }
    assert cells == {
        (count, position) for count in (32, 128, 512) for position in ("front", "middle", "back")
    }
    assert all(
        sum(
            row["record_count"] == count and row["target_position"] == position
            for row in one["inputs"]["cases"]
            if row["split"] == "eval"
        )
        == 4
        for count in (32, 128, 512)
        for position in ("front", "middle", "back")
    )
    assert load_context_dataset(tmp_path / "data")["dataset_sha256"] == one["dataset_sha256"]


def test_exact_key_reduction_preserves_target_and_absence_without_gold_access(tmp_path: Path):
    dataset = context_dataset(tmp_path)
    cases = [row for row in dataset["inputs"]["cases"] if row["split"] == "eval"]
    gold = {row["case_id"]: row for row in dataset["gold"]["cases"]}
    for case in cases:
        context, retained = reduce_tool_output(case, "exact_key")
        if gold[case["case_id"]]["answerable"]:
            assert retained is True
            records = [json.loads(line) for line in context.splitlines()]
            assert len(records) == 1
            assert records[0]["request_id"] == case["lookup_id"]
        else:
            assert retained is True
            assert context == "NO_RECORD_WITH_THIS_REQUEST_ID"
            assert case["lookup_id"] not in case["tool_output"]


@pytest.mark.parametrize("condition", CONDITIONS)
def test_reduction_outputs_are_bounded_and_raw_is_unchanged(tmp_path: Path, condition: str):
    dataset = context_dataset(tmp_path)
    case = next(
        row
        for row in dataset["inputs"]["cases"]
        if row["split"] == "eval"
        and row["record_count"] == 512
        and row["target_position"] == "back"
        and row["lookup_id"].startswith("req-")
    )
    output, _ = reduce_tool_output(case, condition)
    if condition == "raw":
        assert output == case["tool_output"]
    elif condition == "exact_key":
        assert len(output.splitlines()) == 1
    else:
        assert len(output.splitlines()) == 129
        assert len(output.encode()) < len(case["tool_output"].encode())


def test_fixture_runs_score_and_compare_as_pipeline_evidence(tmp_path: Path):
    dataset = context_dataset(tmp_path)
    progress: list[tuple[int, int]] = []
    raw = run_context_condition(
        dataset,
        model="fixture",
        condition="raw",
        split="eval",
        warmups=0,
        fixture=True,
        progress=lambda completed, count: progress.append((completed, count)),
    )
    exact = run_context_condition(
        dataset, model="fixture", condition="exact_key", split="eval", warmups=0, fixture=True
    )
    scored = score_context_run(dataset, exact)
    assert scored["metrics"]["accuracy"] == 1.0
    assert scored["metrics"]["evidence_retention_rate"] == 1.0
    assert scored["metrics"]["context_byte_reduction"] > 0.9
    assert scored["metrics"]["mean_prompt_tokens"] is None
    assert scored["metrics"]["context_window_saturation_rate"] is None
    assert progress[0] == (1, 36)
    assert progress[-1] == (36, 36)
    report = compare_context_runs(dataset, raw, exact, seed=4)
    assert report["accuracy_delta"]["mean_delta_a_minus_b"] == 0
    assert report["accuracy_delta"]["groups"] == 18
    html = render_context_html(report)
    assert "tool-output comparison" in html
    assert "Content-Security-Policy" in html
    assert "No raw output or model response" in html


def test_truncation_fixture_marks_missing_support_as_wrong(tmp_path: Path):
    dataset = context_dataset(tmp_path)
    run = run_context_condition(
        dataset,
        model="fixture",
        condition="head_25pct",
        split="eval",
        warmups=0,
        fixture=True,
    )
    summary = score_context_run(dataset, run)
    assert summary["metrics"]["accuracy"] < 1.0
    assert summary["metrics"]["evidence_retention_rate"] < 1.0


def test_truncation_evidence_retention_tracks_target_location(tmp_path: Path):
    dataset = context_dataset(tmp_path)
    cases = [
        row
        for row in dataset["inputs"]["cases"]
        if row["split"] == "eval"
        and row["record_count"] == 512
        and row["lookup_id"].startswith("req-")
    ]
    retained = {
        (case["target_position"], condition): reduce_tool_output(case, condition)[1]
        for case in cases
        for condition in ("head_25pct", "tail_25pct")
    }
    assert retained[("front", "head_25pct")] is True
    assert retained[("front", "tail_25pct")] is False
    assert retained[("back", "head_25pct")] is False
    assert retained[("back", "tail_25pct")] is True


def test_loader_rejects_tampered_content_even_with_recomputed_file_digest(tmp_path: Path):
    dataset = generate_context_dataset(seed=23, groups_per_split=18)
    out = tmp_path / "data"
    save_context_dataset(dataset, out)
    inputs = json.loads((out / "inputs.json").read_text())
    inputs["cases"][0]["question"] = "Changed question"
    (out / "inputs.json").write_text(json.dumps(inputs))
    with pytest.raises(InputError, match="digest"):
        load_context_dataset(out)


def test_comparison_rejects_model_mismatch(tmp_path: Path):
    dataset = context_dataset(tmp_path)
    first = run_context_condition(
        dataset, model="fixture", condition="raw", split="eval", warmups=0, fixture=True
    )
    second = run_context_condition(
        dataset, model="other", condition="exact_key", split="eval", warmups=0, fixture=True
    )
    with pytest.raises(InputError, match="same model name"):
        compare_context_runs(dataset, first, second)


def test_comparison_rejects_a_model_digest_change(tmp_path: Path):
    dataset = context_dataset(tmp_path)
    first = run_context_condition(
        dataset, model="fixture", condition="raw", split="eval", warmups=0, fixture=True
    )
    second = run_context_condition(
        dataset, model="fixture", condition="exact_key", split="eval", warmups=0, fixture=True
    )
    second["runtime"]["model_digest"] = "different"
    with pytest.raises(InputError, match="same model digest"):
        compare_context_runs(dataset, first, second)


def test_scorer_rejects_changed_context_metadata(tmp_path: Path):
    dataset = context_dataset(tmp_path)
    run = run_context_condition(
        dataset, model="fixture", condition="exact_key", split="eval", warmups=0, fixture=True
    )
    run["rows"][0]["context_bytes"] += 1
    with pytest.raises(InputError, match="context metadata"):
        score_context_run(dataset, run)
