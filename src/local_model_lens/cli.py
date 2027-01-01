"""Command-line interface for LocalModelLens."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .core import compare_runs, generate_dataset, load_dataset, run_model, save_dataset, score_run
from .errors import InputError
from .report import render_html, write_json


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
    run.add_argument(
        "--think-mode", choices=("automatic", "enabled", "disabled"), default="disabled"
    )
    run.add_argument(
        "--fixture", action="store_true", help="use the exact-answer offline test backend"
    )
    run.add_argument("--out", type=Path, required=True)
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
    except (InputError, OSError) as exc:
        print(f"local-model-lens: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
