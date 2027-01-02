"""Summaries for repeated seeded runs of one local evaluation condition."""

from __future__ import annotations

import itertools
import random
import statistics
from typing import Any

from .core import normalize_answer, score_run
from .errors import InputError
from .retrieval_eval import score_retrieval_run

_METRIC_GROUP_KEYS = {
    "accuracy": "group_accuracy",
    "answerable_accuracy": "group_answerable_accuracy",
    "correct_abstention_rate": "group_abstention_accuracy",
    "guarded_accuracy": "group_guarded_accuracy",
    "guarded_correct_abstention_rate": "group_guarded_abstention_accuracy",
}


def summarize_retrieval_replicates(
    dataset: dict[str, Any],
    runs: list[dict[str, Any]],
    *,
    bootstrap_seed: int = 42,
    draws: int = 4000,
) -> dict[str, Any]:
    """Summarize run-to-run variation with a two-way seed and source-group bootstrap."""
    if not isinstance(runs, list) or not 2 <= len(runs) <= 20:
        raise InputError("replicate summary needs from 2 to 20 runs")
    if type(bootstrap_seed) is not int or bootstrap_seed < 0:
        raise InputError("bootstrap_seed must be a non-negative integer")
    if type(draws) is not int or not 100 <= draws <= 100_000:
        raise InputError("draws must be an integer from 100 to 100000")

    scored = [score_retrieval_run(dataset, run) for run in runs]
    if any(not isinstance(item.get("runtime"), dict) for item in scored):
        raise InputError("replicate run runtime metadata must be an object")
    seeds = [int(item["inference"]["seed"]) for item in scored]
    if len(set(seeds)) != len(seeds):
        raise InputError("replicate runs must use distinct model seeds")

    reference = scored[0]
    identity_keys = ("model", "condition", "split")
    inference_keys = ("thinking_mode", "max_output_tokens", "context_length", "temperature")
    for summary in scored[1:]:
        if any(summary[key] != reference[key] for key in identity_keys):
            raise InputError("replicate runs must use the same model, condition, and split")
        if summary["runtime"] != reference["runtime"]:
            raise InputError("replicate runs must use the same model digest and runtime")
        if any(
            summary["inference"].get(key) != reference["inference"].get(key)
            for key in inference_keys
        ):
            raise InputError("replicate runs must use the same inference settings except seed")

    metric_maps = {
        metric: [summary[group_key] for summary in scored]
        for metric, group_key in _METRIC_GROUP_KEYS.items()
    }
    group_ids = sorted(metric_maps["accuracy"][0])
    for metric, maps in metric_maps.items():
        if not group_ids or any(sorted(values) != group_ids for values in maps):
            raise InputError(f"replicate runs have incompatible source groups for {metric}")

    rng = random.Random(bootstrap_seed)
    metric_reports: dict[str, dict[str, Any]] = {}
    for metric, maps in metric_maps.items():
        per_run = [statistics.mean(values.values()) for values in maps]
        estimates = []
        for _ in range(draws):
            sampled_runs = [rng.randrange(len(maps)) for _ in maps]
            sampled_groups = [rng.choice(group_ids) for _ in group_ids]
            estimates.append(
                statistics.mean(
                    maps[run_index][group_id]
                    for run_index in sampled_runs
                    for group_id in sampled_groups
                )
            )
        estimates.sort()
        metric_reports[metric] = {
            "mean_across_runs": statistics.mean(per_run),
            "sample_sd_across_runs": statistics.stdev(per_run),
            "minimum_run": min(per_run),
            "maximum_run": max(per_run),
            "hierarchical_ci95": [
                estimates[round(0.025 * (draws - 1))],
                estimates[round(0.975 * (draws - 1))],
            ],
        }

    case_predictions: list[dict[str, tuple[str, str]]] = []
    for run in runs:
        case_predictions.append({row["case_id"]: _prediction_key(row) for row in run["rows"]})
    pairs = list(itertools.combinations(range(len(runs)), 2))
    case_ids = sorted(case_predictions[0])
    agreements = sum(
        case_predictions[first][case_id] == case_predictions[second][case_id]
        for first, second in pairs
        for case_id in case_ids
    )
    pairwise_agreement = agreements / (len(pairs) * len(case_ids))

    efficiency_keys = (
        "mean_prompt_tokens",
        "mean_context_bytes",
        "context_byte_reduction",
        "context_window_saturation_rate",
    )
    efficiency: dict[str, dict[str, float | None]] = {}
    for key in efficiency_keys:
        values = [summary["metrics"].get(key) for summary in scored]
        numeric = [value for value in values if isinstance(value, (int, float))]
        efficiency[key] = (
            {
                "mean_across_runs": statistics.mean(numeric),
                "sample_sd_across_runs": statistics.stdev(numeric),
                "minimum_run": min(numeric),
                "maximum_run": max(numeric),
            }
            if len(numeric) == len(scored)
            else {
                "mean_across_runs": None,
                "sample_sd_across_runs": None,
                "minimum_run": None,
                "maximum_run": None,
            }
        )

    return {
        "protocol": "lml-query-replicates-v1",
        "dataset_sha256": dataset["dataset_sha256"],
        "model": reference["model"],
        "model_digest": reference["runtime"].get("model_digest"),
        "runtime": reference["runtime"],
        "condition": reference["condition"],
        "split": reference["split"],
        "inference": {**reference["inference"], "seeds": seeds},
        "run_count": len(runs),
        "case_count": len(case_ids),
        "source_group_count": len(group_ids),
        "run_summaries": [
            {
                "seed": seed,
                "metrics": {
                    metric: statistics.mean(maps[metric_index].values())
                    for metric, maps in metric_maps.items()
                },
                "efficiency": {
                    key: scored[metric_index]["metrics"].get(key) for key in efficiency_keys
                },
            }
            for metric_index, seed in enumerate(seeds)
        ],
        "metrics": metric_reports,
        "efficiency": efficiency,
        "prediction_stability": {
            "pair_count": len(pairs),
            "mean_pairwise_answer_agreement": pairwise_agreement,
            "definition": "Normalized parsed answers match; parse errors and missing answers are distinct categories.",
        },
        "bootstrap": {
            "method": "two-way percentile bootstrap over model seeds and paired source groups",
            "draws": draws,
            "seed": bootstrap_seed,
        },
        "limits": [
            "Runs use one model digest, one local runtime, one dataset, and one temperature.",
            "The interval describes variation across these seeds and source groups; it does not establish performance on other datasets or devices.",
            "Repeated seeded runs do not measure changes across model versions or runtime versions.",
        ],
    }


def _prediction_key(row: dict[str, Any]) -> tuple[str, str]:
    parse_error = row.get("parse_error")
    if isinstance(parse_error, str) and parse_error:
        return "parse_error", parse_error
    prediction = row.get("prediction")
    if isinstance(prediction, str):
        return "answer", normalize_answer(prediction)
    return "no_answer", ""


def summarize_graph_replicates(
    dataset: dict[str, Any],
    runs: list[dict[str, Any]],
    *,
    bootstrap_seed: int = 42,
    draws: int = 4000,
) -> dict[str, Any]:
    """Summarize repeated graph-task runs with a seed and source-group bootstrap."""
    if not isinstance(runs, list) or not 2 <= len(runs) <= 20:
        raise InputError("replicate summary needs from 2 to 20 runs")
    if type(bootstrap_seed) is not int or bootstrap_seed < 0:
        raise InputError("bootstrap_seed must be a non-negative integer")
    if type(draws) is not int or not 100 <= draws <= 100_000:
        raise InputError("draws must be an integer from 100 to 100000")

    scored = [score_run(dataset, run) for run in runs]
    if any(not isinstance(item.get("runtime"), dict) for item in scored):
        raise InputError("replicate run runtime metadata must be an object")
    reference = scored[0]
    seeds = [item["inference"]["seed"] for item in scored]
    if len(set(seeds)) != len(seeds):
        raise InputError("replicate runs must use distinct model seeds")
    identity_keys = ("model", "split", "backend")
    setting_keys = (
        "thinking_mode",
        "warmups",
        "max_output_tokens",
        "context_length",
        "temperature",
    )
    for summary in scored[1:]:
        if any(summary[key] != reference[key] for key in identity_keys):
            raise InputError("replicate runs must use the same model and split")
        if summary["runtime"] != reference["runtime"]:
            raise InputError("replicate runs must use the same model digest and runtime")
        if any(
            summary["inference"].get(key) != reference["inference"].get(key) for key in setting_keys
        ):
            raise InputError("replicate runs must use the same inference settings except seed")

    group_keys = {
        "accuracy": "group_accuracy",
        "answerable_accuracy": "group_answerable_accuracy",
        "correct_abstention_rate": "group_correct_abstention_rate",
    }
    group_maps = {
        metric: [summary[group_key] for summary in scored]
        for metric, group_key in group_keys.items()
    }
    group_ids = sorted(group_maps["accuracy"][0])
    if not group_ids or any(
        sorted(values) != group_ids for maps in group_maps.values() for values in maps
    ):
        raise InputError("replicate runs have incompatible source groups")

    rng = random.Random(bootstrap_seed)
    metric_reports: dict[str, dict[str, Any]] = {}
    for metric, maps in group_maps.items():
        per_run = [statistics.mean(values.values()) for values in maps]
        estimates = []
        for _ in range(draws):
            sampled_runs = [rng.randrange(len(maps)) for _ in maps]
            sampled_groups = [rng.choice(group_ids) for _ in group_ids]
            estimates.append(
                statistics.mean(
                    maps[run_index][group_id]
                    for run_index in sampled_runs
                    for group_id in sampled_groups
                )
            )
        estimates.sort()
        metric_reports[metric] = {
            "mean_across_runs": statistics.mean(per_run),
            "sample_sd_across_runs": statistics.stdev(per_run),
            "minimum_run": min(per_run),
            "maximum_run": max(per_run),
            "hierarchical_ci95": [
                estimates[round(0.025 * (draws - 1))],
                estimates[round(0.975 * (draws - 1))],
            ],
        }

    case_predictions = [
        {row["case_id"]: _prediction_key(row) for row in run["rows"]} for run in runs
    ]
    pairs = list(itertools.combinations(range(len(runs)), 2))
    case_ids = sorted(case_predictions[0])
    agreements = sum(
        case_predictions[first][case_id] == case_predictions[second][case_id]
        for first, second in pairs
        for case_id in case_ids
    )
    efficiency_keys = ("generated_tokens_per_second", "mean_client_elapsed_ms")
    efficiency: dict[str, dict[str, float | None]] = {}
    for key in efficiency_keys:
        values = [summary["metrics"].get(key) for summary in scored]
        if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
            numeric = [float(value) for value in values]
            efficiency[key] = {
                "mean_across_runs": statistics.mean(numeric),
                "sample_sd_across_runs": statistics.stdev(numeric),
                "minimum_run": min(numeric),
                "maximum_run": max(numeric),
            }
        else:
            efficiency[key] = {
                "mean_across_runs": None,
                "sample_sd_across_runs": None,
                "minimum_run": None,
                "maximum_run": None,
            }

    return {
        "protocol": "lml-graph-replicates-v1",
        "dataset_sha256": dataset["dataset_sha256"],
        "model": reference["model"],
        "model_digest": reference["runtime"].get("model_digest"),
        "runtime": reference["runtime"],
        "split": reference["split"],
        "inference": {**reference["inference"], "seeds": seeds},
        "run_count": len(runs),
        "case_count": len(case_ids),
        "source_group_count": len(group_ids),
        "run_summaries": [
            {
                "seed": seed,
                "metrics": {
                    metric: statistics.mean(values[index].values())
                    for metric, values in group_maps.items()
                },
                "efficiency": {key: scored[index]["metrics"].get(key) for key in efficiency_keys},
            }
            for index, seed in enumerate(seeds)
        ],
        "metrics": metric_reports,
        "efficiency": efficiency,
        "prediction_stability": {
            "pair_count": len(pairs),
            "mean_pairwise_answer_agreement": agreements / (len(pairs) * len(case_ids)),
            "definition": "Normalized parsed answers match; parse errors and missing answers are distinct categories.",
        },
        "bootstrap": {
            "method": "two-way percentile bootstrap over model seeds and paired source groups",
            "draws": draws,
            "seed": bootstrap_seed,
        },
        "limits": [
            "Runs use one model digest, one local runtime, one dataset, and matched inference settings.",
            "The interval describes variation across these seeds and source groups; it does not establish performance on other datasets or devices.",
            "Repeated seeded runs do not measure changes across model versions or runtime versions.",
        ],
    }
