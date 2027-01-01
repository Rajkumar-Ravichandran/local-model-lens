from __future__ import annotations

import json

import pytest

from local_model_lens.cli import main
from local_model_lens.errors import InputError
from local_model_lens.replicates import summarize_retrieval_replicates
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
