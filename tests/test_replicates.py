from __future__ import annotations

import json

import pytest

from local_model_lens.cli import main
from local_model_lens.core import generate_dataset, run_model, save_dataset
from local_model_lens.errors import InputError
from local_model_lens.replicates import (
    summarize_graph_replicates,
    summarize_retrieval_replicates,
)
from local_model_lens.retrieval_eval import (
    generate_retrieval_dataset,
    run_retrieval_condition,
    save_retrieval_dataset,
)


def _runs(dataset, seeds=(11, 22, 33)):
    return [
        run_retrieval_condition(
            dataset,
            model="fixture",
            condition="bm25_top8",
            warmups=0,
            temperature=0.7,
            seed=seed,
            fixture=True,
        )
        for seed in seeds
    ]


def _graph_runs(dataset, seeds=(11, 22, 33)):
    return [
        run_model(
            dataset,
            model="fixture",
            split="eval",
            warmups=0,
            fixture=True,
            temperature=0.4,
            seed=seed,
        )
        for seed in seeds
    ]


def test_graph_replicates_report_seed_and_group_uncertainty():
    dataset = generate_dataset(seed=17, groups_per_split=16)
    report = summarize_graph_replicates(dataset, _graph_runs(dataset), draws=100)

    assert report["run_count"] == 3
    assert report["case_count"] == 32
    assert report["source_group_count"] == 16
    assert report["inference"]["seeds"] == [11, 22, 33]
    assert report["inference"]["temperature"] == 0.4
    assert report["prediction_stability"]["pair_count"] == 3
    assert report["prediction_stability"]["mean_pairwise_answer_agreement"] == 1.0
    assert report["metrics"]["accuracy"]["mean_across_runs"] == 1.0
    assert report["metrics"]["accuracy"]["hierarchical_ci95"] == [1.0, 1.0]
    assert report["efficiency"]["generated_tokens_per_second"]["mean_across_runs"] is None
    assert report["bootstrap"]["draws"] == 100


def test_graph_replicates_reject_duplicate_seeds():
    dataset = generate_dataset(seed=17, groups_per_split=16)
    with pytest.raises(InputError, match="distinct model seeds"):
        summarize_graph_replicates(dataset, _graph_runs(dataset, seeds=(11, 11)))


def test_graph_replicates_reject_inference_setting_mismatch():
    dataset = generate_dataset(seed=17, groups_per_split=16)
    runs = _graph_runs(dataset, seeds=(11, 22))
    runs[1]["temperature"] = 0.7
    with pytest.raises(InputError, match="same inference settings"):
        summarize_graph_replicates(dataset, runs)


def test_graph_replicates_reject_warmup_mismatch():
    dataset = generate_dataset(seed=17, groups_per_split=16)
    runs = _graph_runs(dataset, seeds=(11, 22))
    runs[1]["warmups"] = 1
    with pytest.raises(InputError, match="same inference settings"):
        summarize_graph_replicates(dataset, runs)


def test_cli_writes_graph_replicate_summary(tmp_path):
    data_dir = tmp_path / "graph-data"
    save_dataset(generate_dataset(seed=17, groups_per_split=16), data_dir)
    dataset = generate_dataset(seed=17, groups_per_split=16)
    run_paths = [tmp_path / "graph-seed-11.json", tmp_path / "graph-seed-22.json"]
    for seed, path in zip((11, 22), run_paths, strict=True):
        run = run_model(
            dataset,
            model="fixture",
            split="eval",
            warmups=0,
            fixture=True,
            seed=seed,
        )
        path.write_text(json.dumps(run), encoding="utf-8")
    output = tmp_path / "graph-replicates.json"
    args = ["run-replicates", "--data", str(data_dir)]
    for path in run_paths:
        args.extend(("--run", str(path)))
    args.extend(("--draws", "100", "--out", str(output)))

    assert main(args) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["run_count"] == 2
    assert report["inference"]["seeds"] == [11, 22]


def test_replicate_summary_reports_stability_and_two_way_intervals():
    dataset = generate_retrieval_dataset(seed=17, groups_per_split=18)
    report = summarize_retrieval_replicates(dataset, _runs(dataset), draws=100)

    assert report["run_count"] == 3
    assert report["runtime"]["ollama_version"] is None
    assert report["case_count"] == 36
    assert report["source_group_count"] == 18
    assert report["inference"]["seeds"] == [11, 22, 33]
    assert [row["seed"] for row in report["run_summaries"]] == [11, 22, 33]
    assert report["prediction_stability"]["pair_count"] == 3
    assert report["prediction_stability"]["mean_pairwise_answer_agreement"] == 1.0
    assert report["metrics"]["accuracy"]["mean_across_runs"] == 1.0
    assert report["metrics"]["accuracy"]["sample_sd_across_runs"] == 0.0
    assert report["metrics"]["accuracy"]["hierarchical_ci95"] == [1.0, 1.0]
    assert report["efficiency"]["mean_prompt_tokens"]["mean_across_runs"] is None
    assert report["efficiency"]["context_byte_reduction"]["mean_across_runs"] > 0.9
    assert report["bootstrap"]["draws"] == 100


def test_replicate_summary_rejects_duplicate_seeds():
    dataset = generate_retrieval_dataset(seed=17, groups_per_split=18)
    with pytest.raises(InputError, match="distinct model seeds"):
        summarize_retrieval_replicates(dataset, _runs(dataset, seeds=(11, 11)))


def test_replicate_summary_rejects_different_conditions():
    dataset = generate_retrieval_dataset(seed=17, groups_per_split=18)
    runs = _runs(dataset, seeds=(11, 22))
    runs[1] = run_retrieval_condition(
        dataset,
        model="fixture",
        condition="raw",
        warmups=0,
        temperature=0.7,
        seed=22,
        fixture=True,
    )
    with pytest.raises(InputError, match="same model, condition, and split"):
        summarize_retrieval_replicates(dataset, runs)


def test_replicate_summary_rejects_different_temperatures():
    dataset = generate_retrieval_dataset(seed=17, groups_per_split=18)
    runs = _runs(dataset, seeds=(11, 22))
    runs[1]["temperature"] = 0.5
    with pytest.raises(InputError, match="same inference settings"):
        summarize_retrieval_replicates(dataset, runs)


def test_replicate_summary_rejects_runtime_mismatch():
    dataset = generate_retrieval_dataset(seed=17, groups_per_split=18)
    runs = _runs(dataset, seeds=(11, 22))
    runs[1]["runtime"] = {"model_digest": "different"}
    with pytest.raises(InputError, match="same model digest and runtime"):
        summarize_retrieval_replicates(dataset, runs)


def test_replicate_summary_rejects_invalid_runtime_metadata():
    dataset = generate_retrieval_dataset(seed=17, groups_per_split=18)
    runs = _runs(dataset, seeds=(11, 22))
    runs[0]["runtime"] = None
    with pytest.raises(InputError, match="runtime metadata must be an object"):
        summarize_retrieval_replicates(dataset, runs)


def test_cli_runs_and_summarizes_seeded_replicates(tmp_path):
    data_dir = tmp_path / "data"
    save_retrieval_dataset(generate_retrieval_dataset(seed=17, groups_per_split=18), data_dir)
    run_paths = [tmp_path / "seed-11.json", tmp_path / "seed-22.json"]
    for seed, run_path in zip((11, 22), run_paths, strict=True):
        assert (
            main(
                [
                    "retrieval-run",
                    "--data",
                    str(data_dir),
                    "--condition",
                    "bm25_top8",
                    "--model",
                    "fixture",
                    "--temperature",
                    "0.7",
                    "--seed",
                    str(seed),
                    "--warmups",
                    "0",
                    "--fixture",
                    "--out",
                    str(run_path),
                ]
            )
            == 0
        )
    report_path = tmp_path / "replicates.json"
    args = ["retrieval-replicates", "--data", str(data_dir)]
    for run_path in run_paths:
        args.extend(("--run", str(run_path)))
    args.extend(("--out", str(report_path)))

    assert main(args) == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["inference"]["seeds"] == [11, 22]
    assert report["run_count"] == 2
