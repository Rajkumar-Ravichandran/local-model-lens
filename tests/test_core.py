from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import pytest

from local_model_lens.core import (
    ABSTAIN,
    _bootstrap_delta,
    _follow_relations,
    _NoRedirect,
    compare_runs,
    generate_dataset,
    load_dataset,
    make_prompt,
    normalize_answer,
    ollama_chat,
    ollama_metadata,
    parse_answer,
    run_model,
    save_dataset,
    score_run,
    validate_loopback_endpoint,
)
from local_model_lens.errors import InputError
from local_model_lens.report import render_html, write_json


def small_dataset(tmp_path: Path):
    generated = generate_dataset(seed=4, groups_per_split=16)
    save_dataset(generated, tmp_path / "data")
    return load_dataset(tmp_path / "data")


def test_generation_is_deterministic_and_keeps_gold_out_of_inputs(tmp_path: Path):
    first = generate_dataset(seed=9, groups_per_split=16)
    second = generate_dataset(seed=9, groups_per_split=16)
    assert first["dataset_sha256"] == second["dataset_sha256"]
    assert first["inputs"] == second["inputs"]
    assert first["gold"] == second["gold"]
    for row in first["inputs"]["cases"]:
        assert "answer" not in row
        assert "support_path" not in row
        assert len(row["facts"]) == row["chain_depth"] + row["decoy_paths"] * (
            row["chain_depth"] - 1
        )
        decoy_edges = [fact for fact in row["facts"] if " --r0--> Decoy-" in fact]
        assert len(decoy_edges) == row["decoy_paths"]
    dev = {row["group_id"] for row in first["inputs"]["cases"] if row["split"] == "dev"}
    evaluation = {row["group_id"] for row in first["inputs"]["cases"] if row["split"] == "eval"}
    assert dev.isdisjoint(evaluation)


def test_generated_difficulty_grid_is_balanced_and_scoring_reports_every_cell(tmp_path: Path):
    dataset = small_dataset(tmp_path)
    result = run_model(dataset, model="fixture", split="eval", fixture=True, warmups=0)
    summary = score_run(dataset, result)
    assert len(summary["slices"]) == 16
    assert all(item["case_count"] == 2 for item in summary["slices"].values())
    assert all(item["answerable_accuracy"] == 1.0 for item in summary["slices"].values())
    assert all(item["correct_abstention_rate"] == 1.0 for item in summary["slices"].values())


def test_graph_run_records_explicit_temperature_and_seed(tmp_path: Path):
    dataset = small_dataset(tmp_path)
    run = run_model(
        dataset,
        model="fixture",
        split="eval",
        fixture=True,
        warmups=0,
        temperature=0.7,
        seed=9,
    )
    assert run["temperature"] == 0.7
    assert run["seed"] == 9
    scored = score_run(dataset, run)
    assert scored["inference"]["temperature"] == 0.7
    assert scored["inference"]["seed"] == 9


@pytest.mark.parametrize("temperature", [-0.01, 2.01, float("nan"), True])
def test_graph_run_rejects_invalid_temperature(tmp_path: Path, temperature):
    with pytest.raises(InputError, match="temperature"):
        run_model(small_dataset(tmp_path), model="fixture", fixture=True, temperature=temperature)


@pytest.mark.parametrize("seed", [-1, 2**31, True])
def test_graph_run_rejects_invalid_seed(tmp_path: Path, seed):
    with pytest.raises(InputError, match="seed"):
        run_model(small_dataset(tmp_path), model="fixture", fixture=True, seed=seed)


def test_dataset_loader_rejects_modified_gold_and_duplicate_ids(tmp_path: Path):
    dataset = generate_dataset(seed=2, groups_per_split=16)
    out = tmp_path / "data"
    save_dataset(dataset, out)
    payload = json.loads((out / "gold.json").read_text())
    payload["cases"][0]["answer"] = "changed"
    (out / "gold.json").write_text(json.dumps(payload))
    with pytest.raises(InputError, match="gold answer|digest"):
        load_dataset(out)

    save_dataset(dataset, out, force=True)
    payload = json.loads((out / "inputs.json").read_text())
    payload["cases"][1]["case_id"] = payload["cases"][0]["case_id"]
    (out / "inputs.json").write_text(json.dumps(payload))
    with pytest.raises(InputError, match="duplicate"):
        load_dataset(out)


def test_dataset_loader_rejects_cross_split_entity_reuse_even_with_new_digest(tmp_path: Path):
    dataset = generate_dataset(seed=10, groups_per_split=16)
    out = tmp_path / "data"
    save_dataset(dataset, out)
    inputs = json.loads((out / "inputs.json").read_text())
    gold = json.loads((out / "gold.json").read_text())
    eval_rows = [row for row in inputs["cases"] if row["group_id"] == "eval-group-0000"]
    for row in eval_rows:
        row["facts"] = [
            fact.replace("Start-0016", "Start-0000")
            .replace("Node-0129", "Node-0001")
            .replace("Target-0016", "Target-0000")
            for fact in row["facts"]
        ]
        row["question"] = row["question"].replace("Start-0016", "Start-0000")
    gold_row = next(
        row
        for row in gold["cases"]
        if row["group_id"] == "eval-group-0000" and row["answer"] != ABSTAIN
    )
    gold_row["answer"] = "Target-0000"
    gold_row["support_path"] = [
        fact.replace("Start-0016", "Start-0000")
        .replace("Node-0129", "Node-0001")
        .replace("Target-0016", "Target-0000")
        for fact in gold_row["support_path"]
    ]
    (out / "inputs.json").write_text(json.dumps(inputs))
    (out / "gold.json").write_text(json.dumps(gold))
    from local_model_lens.core import canonical_json, sha256

    manifest = json.loads((out / "manifest.json").read_text())
    manifest["dataset_sha256"] = sha256(canonical_json(inputs) + b"\n" + canonical_json(gold))
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(InputError, match="entity IDs overlap"):
        load_dataset(out)


def test_dataset_loader_rejects_a_relation_sequence_that_has_no_graph_path(tmp_path: Path):
    dataset = generate_dataset(seed=12, groups_per_split=16)
    out = tmp_path / "data"
    save_dataset(dataset, out)
    inputs = json.loads((out / "inputs.json").read_text())
    row = next(
        case
        for case in inputs["cases"]
        if case["split"] == "eval" and case["relation_sequence"][-1] != "r_missing"
    )
    row["relation_sequence"][0] = "r999"
    (out / "inputs.json").write_text(json.dumps(inputs))
    from local_model_lens.core import canonical_json, sha256

    gold = json.loads((out / "gold.json").read_text())
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["dataset_sha256"] = sha256(canonical_json(inputs) + b"\n" + canonical_json(gold))
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(InputError, match="invalid relation sequence"):
        load_dataset(out)


def test_dataset_loader_rejects_question_text_that_disagrees_with_graph(tmp_path: Path):
    dataset = generate_dataset(seed=13, groups_per_split=16)
    out = tmp_path / "data"
    save_dataset(dataset, out)
    inputs = json.loads((out / "inputs.json").read_text())
    row = next(case for case in inputs["cases"] if case["split"] == "eval")
    row["question"] = row["question"].replace("Which target node", "Which source node")
    (out / "inputs.json").write_text(json.dumps(inputs))
    from local_model_lens.core import canonical_json, sha256

    gold = json.loads((out / "gold.json").read_text())
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["dataset_sha256"] = sha256(canonical_json(inputs) + b"\n" + canonical_json(gold))
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(InputError, match="questions.*do not match"):
        load_dataset(out)


def test_dataset_loader_rejects_ambiguous_full_paths(tmp_path: Path):
    dataset = generate_dataset(seed=14, groups_per_split=16)
    out = tmp_path / "data"
    save_dataset(dataset, out)
    inputs = json.loads((out / "inputs.json").read_text())
    gold = json.loads((out / "gold.json").read_text())
    target = next(case for case in inputs["cases"] if case["decoy_paths"] == 1)
    group_rows = [case for case in inputs["cases"] if case["group_id"] == target["group_id"]]
    group_gold = {case["case_id"]: case for case in gold["cases"]}
    answerable = next(
        case for case in group_rows if group_gold[case["case_id"]]["answer"] != ABSTAIN
    )
    support = group_gold[answerable["case_id"]]["support_path"]
    duplicate_edge = support[0]
    for row in group_rows:
        index = next(i for i, fact in enumerate(row["facts"]) if fact not in support)
        row["facts"][index] = duplicate_edge
    (out / "inputs.json").write_text(json.dumps(inputs))
    from local_model_lens.core import canonical_json, sha256

    manifest = json.loads((out / "manifest.json").read_text())
    manifest["dataset_sha256"] = sha256(canonical_json(inputs) + b"\n" + canonical_json(gold))
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(InputError, match="exactly one full path"):
        load_dataset(out)


def test_path_counter_caps_ambiguous_paths_without_expanding_each_path():
    edges = {
        ("start", "r0"): [("left", "start-left"), ("right", "start-right")],
        ("left", "r1"): [("target", "left-target")],
        ("right", "r1"): [("target", "right-target")],
    }
    assert _follow_relations("start", ["r0", "r1"], edges) == (2, None, None)


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:11434",
        "http://127.0.0.1",
        "http://[::1]:1234/api",
    ],
)
def test_only_loopback_ollama_endpoints_are_accepted(url: str):
    assert validate_loopback_endpoint(url).startswith("http://")


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1:11434",
        "http://example.com",
        "http://127.0.0.1:11434?x=1",
        "http://user:pass@localhost:11434",
        "http://localhost:11434/api/chat",
        "http://localhost:99999",
    ],
)
def test_remote_or_ambiguous_ollama_endpoints_are_rejected(url: str):
    with pytest.raises(InputError):
        validate_loopback_endpoint(url)


def test_ollama_client_sends_fixed_json_request_and_hashes_only_response():
    response = FakeResponse(
        b'{"message":{"content":"{\\"answer\\":\\"Field-0001\\"}","thinking":"synthetic reasoning"},"eval_count":4,"eval_duration":2000000000}'
    )
    opener = FakeOpener([response])
    with patch("local_model_lens.core.urllib.request.build_opener", return_value=opener):
        result = ollama_chat(
            "http://127.0.0.1:11434", "model", [{"role": "user", "content": "synthetic"}]
        )
    request, timeout = opener.calls[0]
    sent = json.loads(request.data)
    assert request.full_url == "http://127.0.0.1:11434/api/chat"
    assert sent["stream"] is False
    assert sent["think"] is False
    assert sent["options"]["temperature"] == 0
    assert sent["options"]["num_ctx"] == 4096
    assert sent["messages"][0]["content"] == "synthetic"
    assert timeout == 120.0
    assert result["timings"]["eval_count"] == 4
    assert len(result["content_sha256"]) == 64
    assert result["content"] == '{"answer":"Field-0001"}'
    assert "thinking" not in result


def test_ollama_client_sends_requested_temperature_and_seed():
    opener = FakeOpener([FakeResponse(b'{"message":{"content":"{\\"answer\\":\\"x\\"}"}}')])
    with patch("local_model_lens.core.urllib.request.build_opener", return_value=opener):
        ollama_chat(
            "http://127.0.0.1",
            "model",
            [{"role": "user", "content": "synthetic"}],
            temperature=0.7,
            seed=9,
        )
    options = json.loads(opener.calls[0][0].data)["options"]
    assert options["temperature"] == 0.7
    assert options["seed"] == 9


@pytest.mark.parametrize("temperature", [-0.01, 2.01, float("nan"), True])
def test_ollama_client_rejects_invalid_temperature(temperature):
    with pytest.raises(InputError, match="temperature"):
        ollama_chat("http://127.0.0.1", "model", [], temperature=temperature)


@pytest.mark.parametrize("seed", [-1, 2**31, True])
def test_ollama_client_rejects_invalid_seed(seed):
    with pytest.raises(InputError, match="seed"):
        ollama_chat("http://127.0.0.1", "model", [], seed=seed)


def test_ollama_client_can_enable_model_thinking():
    opener = FakeOpener([FakeResponse(b'{"message":{"content":"{\\"answer\\":\\"x\\"}"}}')])
    with patch("local_model_lens.core.urllib.request.build_opener", return_value=opener):
        ollama_chat(
            "http://127.0.0.1", "model", [{"role": "user", "content": "synthetic"}], think=True
        )
    sent = json.loads(opener.calls[0][0].data)
    assert sent["think"] is True


def test_ollama_metadata_records_digest_and_quantization():
    opener = FakeOpener(
        [
            FakeResponse(b'{"version":"0.5.0"}'),
            FakeResponse(
                b'{"models":[{"name":"model:latest","digest":"'
                + b"a" * 64
                + b'","size":123,"details":{"family":"qwen","parameter_size":"4B","quantization_level":"Q4_K_M"}}]}'
            ),
        ]
    )
    with patch("local_model_lens.core.urllib.request.build_opener", return_value=opener):
        metadata = ollama_metadata("http://127.0.0.1:11434", "model:latest")
    assert metadata["model_digest"] == "a" * 64
    assert metadata["model_quantization"] == "Q4_K_M"
    assert metadata["ollama_version"] == "0.5.0"


def test_ollama_does_not_follow_redirects():
    assert _NoRedirect().redirect_request(None, None, 302, "Found", {}, "http://127.0.0.2/") is None
    opener = FakeOpener([HTTPError("http://127.0.0.1/api/chat", 302, "Found", {}, None)])
    with (
        patch("local_model_lens.core.urllib.request.build_opener", return_value=opener),
        pytest.raises(InputError, match="HTTP 302"),
    ):
        ollama_chat("http://127.0.0.1", "model", [{"role": "user", "content": "x"}])
    assert opener.calls[0][0].full_url == "http://127.0.0.1:11434/api/chat"


def test_prompt_has_no_gold_or_answerability_label():
    dataset = generate_dataset(seed=7, groups_per_split=16)
    row = dataset["inputs"]["cases"][0]
    prompt = make_prompt(row)
    combined = "\n".join(message["content"] for message in prompt)
    assert not any(token in combined for token in ('"gold"', "support_path", "answerable:"))
    assert not any(key in row for key in ("answer", "gold", "support_path", "answerable"))
    assert row["case_id"] not in combined
    assert "answerable" not in combined
    assert "support_path" not in combined


def test_answer_parser_is_strict_and_normalization_is_stable():
    assert parse_answer('{"answer":"Field-0001."}') == ("Field-0001.", None)
    assert parse_answer("not json") == (None, "invalid_json")
    assert parse_answer('{"answer":"x","extra":1}') == (None, "invalid_shape")
    assert normalize_answer("ＦＩＥＬＤ-0001. ") == "field-0001"


def test_fixture_runner_scores_all_cases_and_does_not_store_raw_output(tmp_path: Path):
    dataset = small_dataset(tmp_path)
    result = run_model(dataset, model="fixture-model", split="eval", fixture=True, warmups=0)
    summary = score_run(dataset, result)
    assert summary["metrics"]["accuracy"] == 1.0
    assert summary["metrics"]["request_error_count"] == 0
    assert all("raw_response" not in row for row in result["rows"])


def test_scorer_recomputes_correctness_and_rejects_partial_runs(tmp_path: Path):
    dataset = small_dataset(tmp_path)
    result = run_model(dataset, model="fixture-model", split="eval", fixture=True, warmups=0)
    result["rows"][0]["correct"] = False
    assert score_run(dataset, result)["metrics"]["accuracy"] == 1.0
    missing_prediction = {**result, "rows": [dict(row) for row in result["rows"]]}
    missing_prediction["rows"][0].pop("prediction")
    with pytest.raises(InputError, match="prediction field is required"):
        score_run(dataset, missing_prediction)
    result["rows"].pop()
    with pytest.raises(InputError, match="one result"):
        score_run(dataset, result)


def test_comparison_pairs_groups_and_deterministically_bootstraps(tmp_path: Path):
    dataset = small_dataset(tmp_path)
    run_a = run_model(dataset, model="perfect", split="eval", fixture=True, warmups=0)
    run_b = run_model(dataset, model="baseline", split="eval", fixture=True, warmups=0)
    gold_by_id = {row["case_id"]: row for row in dataset["gold"]["cases"]}
    for row in run_b["rows"]:
        gold = gold_by_id[row["case_id"]]
        group_index = int(gold["group_id"].rsplit("-", 1)[1])
        if gold["answer"] == ABSTAIN and group_index % 2:
            row["prediction"] = "wrong-target"
        elif gold["answer"] != ABSTAIN and group_index % 2 == 0:
            row["prediction"] = ABSTAIN
    report = compare_runs(dataset, run_a, run_b, seed=3)
    again = compare_runs(dataset, run_a, run_b, seed=3)
    assert report == again
    assert report["accuracy_delta"]["groups"] == 16
    assert report["accuracy_delta"]["mean_delta_a_minus_b"] == 0.5
    assert report["answerable_accuracy_delta"]["mean_delta_a_minus_b"] == 0.5
    assert report["correct_abstention_rate_delta"]["mean_delta_a_minus_b"] == 0.5
    assert report["accuracy_delta"]["ci95"] == [0.5, 0.5]
    for metric in ("answerable_accuracy_delta", "correct_abstention_rate_delta"):
        low, high = report[metric]["ci95"]
        assert low < 0.5 < high


def test_bootstrap_does_not_report_an_interval_for_too_few_paired_groups():
    values = {f"group-{index}": 1.0 for index in range(9)}
    result = _bootstrap_delta(values, values, seed=3)
    assert result["groups"] == 9
    assert result["ci95"] is None
    assert result["reason"] == "fewer than 10 paired source groups"


def test_comparison_rejects_different_dataset_digests(tmp_path: Path):
    first = small_dataset(tmp_path)
    other = generate_dataset(seed=5, groups_per_split=16)
    run_a = run_model(first, model="a", split="eval", fixture=True, warmups=0)
    run_b = run_model(other, model="b", split="eval", fixture=True, warmups=0)
    with pytest.raises(InputError, match="same dataset"):
        compare_runs(first, run_a, run_b)


def test_comparison_rejects_different_thinking_modes(tmp_path: Path):
    dataset = small_dataset(tmp_path)
    run_a = run_model(dataset, model="a", split="eval", fixture=True, warmups=0)
    run_b = run_model(dataset, model="b", split="eval", fixture=True, warmups=0, think=True)
    with pytest.raises(InputError, match="same thinking mode"):
        compare_runs(dataset, run_a, run_b)


@pytest.mark.parametrize(
    ("temperature", "seed", "message"),
    [(0.7, 20270101, "same temperature"), (0.0, 9, "same seed")],
)
def test_comparison_rejects_different_sampling_settings(
    tmp_path: Path, temperature: float, seed: int, message: str
):
    dataset = small_dataset(tmp_path)
    run_a = run_model(dataset, model="a", fixture=True, warmups=0)
    run_b = run_model(
        dataset, model="b", fixture=True, warmups=0, temperature=temperature, seed=seed
    )
    with pytest.raises(InputError, match=message):
        compare_runs(dataset, run_a, run_b)


def test_report_escapes_model_names_and_uses_no_external_assets(tmp_path: Path):
    dataset = small_dataset(tmp_path)
    run_a = run_model(
        dataset, model="<script>alert(1)</script>", split="eval", fixture=True, warmups=0
    )
    run_b = run_model(dataset, model="safe", split="eval", fixture=True, warmups=0)
    report = compare_runs(dataset, run_a, run_b)
    for key in (
        "accuracy_delta",
        "answerable_accuracy_delta",
        "correct_abstention_rate_delta",
    ):
        report[key].update(ci95=None, mean_delta_a_minus_b=None, groups=9)
    page = render_html(report)
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "<script>alert(1)</script>" not in page
    assert "default-src 'none'" in page
    assert "Answerable accuracy" in page
    assert "Correct abstention rate" in page
    assert "group-bootstrap interval" in page
    assert "temperature: 0.0" in page
    assert "seed: 20270101" in page
    assert page.count("not estimated") >= 6
    assert "https://" not in page


def test_json_report_refuses_a_symlinked_temporary_output(tmp_path: Path):
    target = tmp_path / "protected.txt"
    target.write_text("keep")
    (tmp_path / "report.json.tmp").symlink_to(target)
    with pytest.raises(InputError, match="temporary output"):
        write_json(tmp_path / "report.json", {"result": "safe"})
    assert target.read_text() == "keep"


def test_failed_local_requests_remain_visible_without_retry(tmp_path: Path):
    dataset = small_dataset(tmp_path)
    metadata = {
        "ollama_version": "0.1",
        "model_digest": "a" * 64,
        "model_size_bytes": 100,
        "model_family": "test",
        "model_parameter_size": "4B",
        "model_quantization": "Q4_K_M",
    }
    with (
        patch("local_model_lens.core.ollama_metadata", return_value=metadata),
        patch(
            "local_model_lens.core.ollama_chat", side_effect=InputError("connection failed")
        ) as chat,
    ):
        result = run_model(
            dataset,
            model="local",
            split="eval",
            warmups=0,
            temperature=0.7,
            seed=9,
        )
    assert chat.call_count == 32
    assert all(call.kwargs["temperature"] == 0.7 for call in chat.call_args_list)
    assert all(call.kwargs["seed"] == 9 for call in chat.call_args_list)
    assert all(row["parse_error"] == "request_error" for row in result["rows"])
    assert score_run(dataset, result)["metrics"]["request_error_count"] == 32


def test_abstention_is_not_counted_as_answerable_success(tmp_path: Path):
    dataset = small_dataset(tmp_path)
    result = run_model(dataset, model="fixture-model", split="eval", fixture=True, warmups=0)
    answerable = next(row for row in result["rows"] if row["answerable"])
    answerable["prediction"] = ABSTAIN
    summary = score_run(dataset, result)
    assert summary["metrics"]["answerable_accuracy"] < 1
    assert summary["metrics"]["correct_abstention_rate"] == 1


class FakeResponse:
    def __init__(self, payload: bytes):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self, limit: int = -1):
        return self.payload if limit < 0 else self.payload[:limit]


class FakeOpener:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def open(self, request, timeout=None):
        self.calls.append((request, timeout))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response
