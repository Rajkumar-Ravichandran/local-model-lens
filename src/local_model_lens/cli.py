"""Command-line interface for LocalModelLens."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .context_eval import (
    CONDITIONS,
    compare_context_runs,
    generate_context_dataset,
    load_context_dataset,
    render_context_html,
    run_context_condition,
    save_context_dataset,
    score_context_run,
)
from .core import compare_runs, generate_dataset, load_dataset, run_model, save_dataset, score_run
from .errors import InputError
from .replicates import summarize_graph_replicates, summarize_retrieval_replicates
from .report import render_html, write_json
from .retrieval_eval import CONDITIONS as RETRIEVAL_CONDITIONS
from .retrieval_eval import (
    compare_retrieval_runs,
    generate_retrieval_dataset,
    load_retrieval_dataset,
    run_retrieval_condition,
    save_retrieval_dataset,
    score_retrieval_run,
)


def _load_run(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 32 * 1024 * 1024:
        raise InputError(f"run must be a regular JSON file below 32 MiB: {path.name}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise InputError(f"cannot read run JSON {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise InputError("run file must contain a JSON object")
    return value


def _check_output(path: Path, inputs: list[Path]) -> None:
    resolved = path.resolve()
    if any(resolved == source.resolve() for source in inputs):
        raise InputError(f"output path would replace an input file: {path}")
    if path.is_symlink() or path.is_dir():
        raise InputError(f"output path must be a regular file and must not be a symlink: {path}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-model-lens",
        description="Compare local language models on controlled evidence tasks.",
    )
    parser.add_argument("--version", action="version", version=f"local-model-lens {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="generate the deterministic synthetic dataset")
    generate.add_argument("--out", type=Path, required=True)
    generate.add_argument("--seed", type=int, default=20270101)
    generate.add_argument("--groups-per-split", type=int, default=80)
    generate.add_argument(
        "--force", action="store_true", help="replace this dataset's three generated files"
    )
    run = commands.add_parser("run", help="run one model on a local Ollama instance")
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--endpoint", default="http://127.0.0.1:11434")
    run.add_argument("--split", choices=("dev", "eval"), default="eval")
    run.add_argument("--warmups", type=int, default=2)
    run.add_argument("--max-output-tokens", type=int, default=128)
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--seed", type=int, default=20270101)
    run.add_argument(
        "--think-mode", choices=("automatic", "enabled", "disabled"), default="disabled"
    )
    run.add_argument(
        "--fixture", action="store_true", help="use the exact-answer offline test backend"
    )
    run.add_argument("--out", type=Path, required=True)
    run_replicates = commands.add_parser(
        "run-replicates", help="summarize repeated seeded graph benchmark runs"
    )
    run_replicates.add_argument("--data", type=Path, required=True)
    run_replicates.add_argument(
        "--run",
        dest="run_paths",
        type=Path,
        action="append",
        required=True,
        metavar="RUN_JSON",
        help="run file; repeat this option for each seed",
    )
    run_replicates.add_argument("--bootstrap-seed", type=int, default=42)
    run_replicates.add_argument("--draws", type=int, default=4000)
    run_replicates.add_argument("--out", type=Path, required=True)
    score = commands.add_parser("score", help="score one complete run")
    score.add_argument("--data", type=Path, required=True)
    score.add_argument("--run", dest="run_path", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    compare = commands.add_parser("compare", help="compare two complete runs on the same dataset")
    compare.add_argument("--data", type=Path, required=True)
    compare.add_argument("--first", type=Path, required=True)
    compare.add_argument("--second", type=Path, required=True)
    compare.add_argument("--seed", type=int, default=42)
    compare.add_argument("--json-out", type=Path, required=True)
    compare.add_argument("--html-out", type=Path, required=True)
    context_generate = commands.add_parser(
        "context-generate", help="generate paired structured tool-output cases"
    )
    context_generate.add_argument("--out", type=Path, required=True)
    context_generate.add_argument("--seed", type=int, default=20270102)
    context_generate.add_argument("--groups-per-split", type=int, default=18)
    context_generate.add_argument("--force", action="store_true")
    context_run = commands.add_parser(
        "context-run", help="run one tool-output reduction condition on Ollama"
    )
    context_run.add_argument("--data", type=Path, required=True)
    context_run.add_argument("--condition", choices=CONDITIONS, required=True)
    context_run.add_argument("--model", required=True)
    context_run.add_argument("--endpoint", default="http://127.0.0.1:11434")
    context_run.add_argument("--split", choices=("dev", "eval"), default="eval")
    context_run.add_argument("--warmups", type=int, default=1)
    context_run.add_argument("--max-output-tokens", type=int, default=64)
    context_run.add_argument(
        "--think-mode", choices=("automatic", "enabled", "disabled"), default="disabled"
    )
    context_run.add_argument("--fixture", action="store_true")
    context_run.add_argument("--out", type=Path, required=True)
    context_score = commands.add_parser("context-score", help="score one tool-output run")
    context_score.add_argument("--data", type=Path, required=True)
    context_score.add_argument("--run", dest="run_path", type=Path, required=True)
    context_score.add_argument("--out", type=Path, required=True)
    context_compare = commands.add_parser(
        "context-compare", help="compare paired tool-output conditions"
    )
    context_compare.add_argument("--data", type=Path, required=True)
    context_compare.add_argument("--first", type=Path, required=True)
    context_compare.add_argument("--second", type=Path, required=True)
    context_compare.add_argument("--seed", type=int, default=42)
    context_compare.add_argument("--json-out", type=Path, required=True)
    context_compare.add_argument("--html-out", type=Path, required=True)
    retrieval_generate = commands.add_parser(
        "retrieval-generate", help="generate natural-language record-retrieval cases"
    )
    retrieval_generate.add_argument("--out", type=Path, required=True)
    retrieval_generate.add_argument("--seed", type=int, default=20270103)
    retrieval_generate.add_argument("--groups-per-split", type=int, default=36)
    retrieval_generate.add_argument("--force", action="store_true")
    retrieval_run = commands.add_parser(
        "retrieval-run", help="run one query-aware retrieval condition on Ollama"
    )
    retrieval_run.add_argument("--data", type=Path, required=True)
    retrieval_run.add_argument("--condition", choices=RETRIEVAL_CONDITIONS, required=True)
    retrieval_run.add_argument("--model", required=True)
    retrieval_run.add_argument("--endpoint", default="http://127.0.0.1:11434")
    retrieval_run.add_argument("--split", choices=("dev", "eval"), default="eval")
    retrieval_run.add_argument("--warmups", type=int, default=1)
    retrieval_run.add_argument("--max-output-tokens", type=int, default=64)
    retrieval_run.add_argument(
        "--temperature", type=float, default=0.0, help="sampling temperature from 0 to 2"
    )
    retrieval_run.add_argument("--seed", type=int, default=20270101, help="Ollama model seed")
    retrieval_run.add_argument(
        "--think-mode", choices=("automatic", "enabled", "disabled"), default="disabled"
    )
    retrieval_run.add_argument("--fixture", action="store_true")
    retrieval_run.add_argument("--out", type=Path, required=True)
    retrieval_score = commands.add_parser("retrieval-score", help="score one retrieval run")
    retrieval_score.add_argument("--data", type=Path, required=True)
    retrieval_score.add_argument("--run", dest="run_path", type=Path, required=True)
    retrieval_score.add_argument("--out", type=Path, required=True)
    retrieval_compare = commands.add_parser(
        "retrieval-compare", help="compare paired query-aware retrieval conditions"
    )
    retrieval_compare.add_argument("--data", type=Path, required=True)
    retrieval_compare.add_argument("--first", type=Path, required=True)
    retrieval_compare.add_argument("--second", type=Path, required=True)
    retrieval_compare.add_argument("--seed", type=int, default=42)
    retrieval_compare.add_argument("--json-out", type=Path, required=True)
    retrieval_compare.add_argument("--html-out", type=Path, required=True)
    retrieval_replicates = commands.add_parser(
        "retrieval-replicates", help="summarize repeated seeded runs of one retrieval condition"
    )
    retrieval_replicates.add_argument("--data", type=Path, required=True)
    retrieval_replicates.add_argument(
        "--run",
        dest="run_paths",
        type=Path,
        action="append",
        required=True,
        metavar="RUN_JSON",
        help="run file; repeat this option for each seed",
    )
    retrieval_replicates.add_argument("--bootstrap-seed", type=int, default=42)
    retrieval_replicates.add_argument("--draws", type=int, default=4000)
    retrieval_replicates.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "generate":
            dataset = generate_dataset(seed=args.seed, groups_per_split=args.groups_per_split)
            save_dataset(dataset, args.out, force=args.force)
            print(
                json.dumps(
                    {
                        "dataset_sha256": dataset["dataset_sha256"],
                        "cases": len(dataset["inputs"]["cases"]),
                        "out": str(args.out),
                    },
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "run":
            _check_output(
                args.out,
                [args.data / "inputs.json", args.data / "gold.json", args.data / "manifest.json"],
            )
            dataset = load_dataset(args.data)
            result = run_model(
                dataset,
                model=args.model,
                endpoint=args.endpoint,
                split=args.split,
                warmups=args.warmups,
                max_output_tokens=args.max_output_tokens,
                think={"automatic": None, "enabled": True, "disabled": False}[args.think_mode],
                temperature=args.temperature,
                seed=args.seed,
                fixture=args.fixture,
            )
            summary = score_run(dataset, result)
            write_json(args.out, result)
            print(
                json.dumps(
                    {
                        "model": args.model,
                        "case_count": result["case_count"],
                        "accuracy": summary["metrics"]["accuracy"],
                        "out": str(args.out),
                    },
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "run-replicates":
            dataset = load_dataset(args.data)
            runs = [_load_run(path) for path in args.run_paths]
            _check_output(
                args.out,
                [
                    *args.run_paths,
                    args.data / "inputs.json",
                    args.data / "gold.json",
                    args.data / "manifest.json",
                ],
            )
            report = summarize_graph_replicates(
                dataset, runs, bootstrap_seed=args.bootstrap_seed, draws=args.draws
            )
            write_json(args.out, report)
            print(json.dumps({"runs": report["run_count"], "out": str(args.out)}, sort_keys=True))
            return 0
        if args.command == "score":
            _check_output(
                args.out,
                [
                    args.run_path,
                    args.data / "inputs.json",
                    args.data / "gold.json",
                    args.data / "manifest.json",
                ],
            )
            summary = score_run(load_dataset(args.data), _load_run(args.run_path))
            write_json(args.out, summary)
            print(json.dumps(summary["metrics"], sort_keys=True))
            return 0
        if args.command == "compare":
            dataset = load_dataset(args.data)
            report = compare_runs(
                dataset, _load_run(args.first), _load_run(args.second), seed=args.seed
            )
            if args.json_out.resolve() == args.html_out.resolve():
                raise InputError("JSON and HTML output paths must be different")
            sources = [
                args.first,
                args.second,
                args.data / "inputs.json",
                args.data / "gold.json",
                args.data / "manifest.json",
            ]
            _check_output(args.json_out, sources)
            _check_output(args.html_out, sources)
            write_json(args.json_out, report)
            args.html_out.parent.mkdir(parents=True, exist_ok=True)
            temp = args.html_out.with_name(args.html_out.name + ".tmp")
            if temp.is_symlink() or temp.is_dir():
                raise InputError(f"temporary HTML output must be a regular file path: {temp}")
            temp.write_text(render_html(report), encoding="utf-8")
            temp.replace(args.html_out)
            print(
                json.dumps(
                    {
                        "models": [report["first"]["model"], report["second"]["model"]],
                        "accuracy_delta": report["accuracy_delta"],
                        "json_out": str(args.json_out),
                        "html_out": str(args.html_out),
                    },
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "context-generate":
            dataset = generate_context_dataset(
                seed=args.seed, groups_per_split=args.groups_per_split
            )
            save_context_dataset(dataset, args.out, force=args.force)
            print(
                json.dumps(
                    {
                        "dataset_sha256": dataset["dataset_sha256"],
                        "cases": len(dataset["inputs"]["cases"]),
                        "groups_per_split": dataset["groups_per_split"],
                        "out": str(args.out),
                    },
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "context-run":
            _check_output(
                args.out,
                [args.data / "inputs.json", args.data / "gold.json", args.data / "manifest.json"],
            )
            dataset = load_context_dataset(args.data)
            total = sum(row["split"] == args.split for row in dataset["inputs"]["cases"])
            print(f"Running {args.condition}: 0/{total} cases", file=sys.stderr, flush=True)
            result = run_context_condition(
                dataset,
                model=args.model,
                condition=args.condition,
                endpoint=args.endpoint,
                split=args.split,
                warmups=args.warmups,
                max_output_tokens=args.max_output_tokens,
                think={"automatic": None, "enabled": True, "disabled": False}[args.think_mode],
                fixture=args.fixture,
                progress=lambda completed, count: (
                    print(
                        f"Running {args.condition}: {completed}/{count} cases",
                        file=sys.stderr,
                        flush=True,
                    )
                    if completed == count or completed % 10 == 0
                    else None
                ),
            )
            write_json(args.out, result)
            print(
                json.dumps(
                    {
                        "condition": result["condition"],
                        "cases": result["case_count"],
                        "out": str(args.out),
                    },
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "context-score":
            _check_output(
                args.out,
                [
                    args.run_path,
                    args.data / "inputs.json",
                    args.data / "gold.json",
                    args.data / "manifest.json",
                ],
            )
            summary = score_context_run(load_context_dataset(args.data), _load_run(args.run_path))
            write_json(args.out, summary)
            print(json.dumps(summary["metrics"], sort_keys=True))
            return 0
        if args.command == "context-compare":
            dataset = load_context_dataset(args.data)
            report = compare_context_runs(
                dataset, _load_run(args.first), _load_run(args.second), seed=args.seed
            )
            if args.json_out.resolve() == args.html_out.resolve():
                raise InputError("JSON and HTML output paths must be different")
            sources = [
                args.first,
                args.second,
                args.data / "inputs.json",
                args.data / "gold.json",
                args.data / "manifest.json",
            ]
            _check_output(args.json_out, sources)
            _check_output(args.html_out, sources)
            write_json(args.json_out, report)
            args.html_out.parent.mkdir(parents=True, exist_ok=True)
            temp = args.html_out.with_name(args.html_out.name + ".tmp")
            if temp.is_symlink() or temp.is_dir():
                raise InputError(f"temporary HTML output must be a regular file path: {temp}")
            temp.write_text(render_context_html(report), encoding="utf-8")
            temp.replace(args.html_out)
            print(
                json.dumps(
                    {
                        "conditions": [report["first"]["condition"], report["second"]["condition"]],
                        "accuracy_delta": report["accuracy_delta"]["mean_delta_a_minus_b"],
                        "json_out": str(args.json_out),
                        "html_out": str(args.html_out),
                    },
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "retrieval-generate":
            dataset = generate_retrieval_dataset(
                seed=args.seed, groups_per_split=args.groups_per_split
            )
            save_retrieval_dataset(dataset, args.out, force=args.force)
            print(
                json.dumps(
                    {
                        "dataset_sha256": dataset["dataset_sha256"],
                        "cases": len(dataset["inputs"]["cases"]),
                        "groups_per_split": dataset["groups_per_split"],
                        "out": str(args.out),
                    },
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "retrieval-run":
            _check_output(
                args.out,
                [args.data / "inputs.json", args.data / "gold.json", args.data / "manifest.json"],
            )
            dataset = load_retrieval_dataset(args.data)
            total = sum(row["split"] == args.split for row in dataset["inputs"]["cases"])
            print(f"Running {args.condition}: 0/{total} cases", file=sys.stderr, flush=True)
            result = run_retrieval_condition(
                dataset,
                model=args.model,
                condition=args.condition,
                endpoint=args.endpoint,
                split=args.split,
                warmups=args.warmups,
                max_output_tokens=args.max_output_tokens,
                think={"automatic": None, "enabled": True, "disabled": False}[args.think_mode],
                temperature=args.temperature,
                seed=args.seed,
                fixture=args.fixture,
                progress=lambda completed, count: (
                    print(
                        f"Running {args.condition}: {completed}/{count} cases",
                        file=sys.stderr,
                        flush=True,
                    )
                    if completed == count or completed % 10 == 0
                    else None
                ),
            )
            write_json(args.out, result)
            print(
                json.dumps(
                    {
                        "condition": result["condition"],
                        "cases": result["case_count"],
                        "out": str(args.out),
                    },
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "retrieval-score":
            _check_output(
                args.out,
                [
                    args.run_path,
                    args.data / "inputs.json",
                    args.data / "gold.json",
                    args.data / "manifest.json",
                ],
            )
            summary = score_retrieval_run(
                load_retrieval_dataset(args.data), _load_run(args.run_path)
            )
            write_json(args.out, summary)
            print(json.dumps(summary["metrics"], sort_keys=True))
            return 0
        if args.command == "retrieval-replicates":
            dataset = load_retrieval_dataset(args.data)
            runs = [_load_run(path) for path in args.run_paths]
            _check_output(
                args.out,
                [
                    *args.run_paths,
                    args.data / "inputs.json",
                    args.data / "gold.json",
                    args.data / "manifest.json",
                ],
            )
            report = summarize_retrieval_replicates(
                dataset, runs, bootstrap_seed=args.bootstrap_seed, draws=args.draws
            )
            write_json(args.out, report)
            print(json.dumps({"runs": report["run_count"], "out": str(args.out)}, sort_keys=True))
            return 0
        if args.command == "retrieval-compare":
            dataset = load_retrieval_dataset(args.data)
            report = compare_retrieval_runs(
                dataset, _load_run(args.first), _load_run(args.second), seed=args.seed
            )
            if args.json_out.resolve() == args.html_out.resolve():
                raise InputError("JSON and HTML output paths must be different")
            sources = [
                args.first,
                args.second,
                args.data / "inputs.json",
                args.data / "gold.json",
                args.data / "manifest.json",
            ]
            _check_output(args.json_out, sources)
            _check_output(args.html_out, sources)
            write_json(args.json_out, report)
            args.html_out.parent.mkdir(parents=True, exist_ok=True)
            temp = args.html_out.with_name(args.html_out.name + ".tmp")
            if temp.is_symlink() or temp.is_dir():
                raise InputError(f"temporary HTML output must be a regular file path: {temp}")
            temp.write_text(
                render_context_html(report, title="Query-aware retrieval comparison"),
                encoding="utf-8",
            )
            temp.replace(args.html_out)
            print(
                json.dumps(
                    {
                        "conditions": [report["first"]["condition"], report["second"]["condition"]],
                        "accuracy_delta": report["accuracy_delta"]["mean_delta_a_minus_b"],
                        "json_out": str(args.json_out),
                        "html_out": str(args.html_out),
                    },
                    sort_keys=True,
                )
            )
            return 0
    except (InputError, OSError) as exc:
        print(f"local-model-lens: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
