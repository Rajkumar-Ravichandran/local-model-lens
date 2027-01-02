"""Deterministic data generation, local inference, and paired scoring."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import platform
import random
import re
import socket
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .errors import InputError

PROTOCOL = "lml-graph-branch-v2"
MAX_DATA_BYTES = 16 * 1024 * 1024
MAX_RESPONSE_BYTES = 64 * 1024
CONTEXT_LENGTH = 4096
ABSTAIN = "NOT_IN_EVIDENCE"


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def _entity(prefix: str, value: int) -> str:
    return f"{prefix}-{value:04d}"


def _follow_relations(
    start: str,
    relations: list[str],
    edges: dict[tuple[str, str], list[tuple[str, str]]],
) -> tuple[int, str | None, list[str] | None]:
    counts = {start: 1}
    unique_paths = {start: []}
    for relation in relations:
        next_counts: dict[str, int] = defaultdict(int)
        next_paths: dict[str, list[str]] = {}
        for node, path_count in counts.items():
            for destination, fact in edges.get((node, relation), []):
                next_counts[destination] = min(2, next_counts[destination] + path_count)
                if next_counts[destination] == 1 and path_count == 1:
                    next_paths[destination] = [*unique_paths[node], fact]
                else:
                    next_paths.pop(destination, None)
        counts = next_counts
        unique_paths = next_paths
    total_paths = min(2, sum(counts.values()))
    if total_paths != 1:
        return total_paths, None, None
    destination = next(iter(counts))
    return 1, destination, unique_paths[destination]


def generate_dataset(*, seed: int = 20270101, groups_per_split: int = 80) -> dict[str, Any]:
    if type(seed) is not int or seed < 0:
        raise InputError("seed must be a non-negative integer")
    if (
        type(groups_per_split) is not int
        or not 16 <= groups_per_split <= 256
        or groups_per_split % 16
    ):
        raise InputError("groups_per_split must be a multiple of 16 from 16 to 256")
    inputs: list[dict[str, Any]] = []
    gold: list[dict[str, Any]] = []
    split_entities: dict[str, set[str]] = {"dev": set(), "eval": set()}
    rng = random.Random(seed)
    for split_index, split in enumerate(("dev", "eval")):
        offset = split_index * groups_per_split
        for local_index in range(groups_per_split):
            group_number = offset + local_index
            group_id = f"{split}-group-{local_index:04d}"
            depths = (2, 3, 4, 6)
            distractor_levels = (0, 1, 3, 7)
            cell = local_index % 16
            depth = depths[cell % len(depths)]
            distractor_edges = distractor_levels[cell // len(depths)]
            start = _entity("Start", group_number)
            target = _entity("Target", group_number)
            chain_nodes = [start]
            chain_nodes.extend(
                _entity("Node", group_number * 8 + index) for index in range(1, depth)
            )
            chain_nodes.append(target)
            relations = [f"r{index}" for index in range(depth)]
            chain_facts = [
                f"{chain_nodes[index]} --{relation}--> {chain_nodes[index + 1]}."
                for index, relation in enumerate(relations)
            ]
            facts = list(chain_facts)
            for branch_index in range(distractor_edges):
                branch_nodes = [start]
                branch_nodes.extend(
                    f"Decoy-{group_number:05d}-{branch_index:02d}-{node_index:02d}"
                    for node_index in range(1, depth)
                )
                for relation_index, relation in enumerate(relations[:-1]):
                    facts.append(
                        f"{branch_nodes[relation_index]} --{relation}--> "
                        f"{branch_nodes[relation_index + 1]}."
                    )
            split_entities[split].update(
                entity
                for fact in facts
                for entity in re.findall(r"\b(?:Start|Node|Target|Decoy)-[\w-]+\b", fact)
            )
            rng.shuffle(facts)
            path_question = (
                f"Start at {start}. Follow these relations in order: {', '.join(relations)}. "
                "Which target node do you reach? Return its exact ID."
            )
            missing_relation = "r_missing"
            missing_question = (
                f"Start at {start}. Follow these relations in order: "
                f"{', '.join((*relations, missing_relation))}. Which target node do you reach? "
                f"If no path exists, answer exactly {ABSTAIN}."
            )
            cases = (
                (path_question, target, chain_facts, relations),
                (missing_question, ABSTAIN, [], [*relations, missing_relation]),
            )
            for case_index, (question, answer, support_path, query_relations) in enumerate(cases):
                case_id = f"{split}-case-{group_number:05d}-{case_index}"
                inputs.append(
                    {
                        "case_id": case_id,
                        "group_id": group_id,
                        "split": split,
                        "chain_depth": depth,
                        "decoy_paths": distractor_edges,
                        "relation_sequence": query_relations,
                        "facts": facts,
                        "question": question,
                    }
                )
                gold.append(
                    {
                        "case_id": case_id,
                        "group_id": group_id,
                        "answer": answer,
                        "support_path": support_path,
                    }
                )
    if split_entities["dev"] & split_entities["eval"]:
        raise AssertionError("generated entity pools overlap across splits")
    input_payload = {"schema_version": 1, "protocol": PROTOCOL, "seed": seed, "cases": inputs}
    gold_payload = {"schema_version": 1, "protocol": PROTOCOL, "seed": seed, "cases": gold}
    dataset_digest = sha256(canonical_json(input_payload) + b"\n" + canonical_json(gold_payload))
    return {
        "schema_version": 1,
        "protocol": PROTOCOL,
        "seed": seed,
        "groups_per_split": groups_per_split,
        "dataset_sha256": dataset_digest,
        "inputs": input_payload,
        "gold": gold_payload,
    }


def save_dataset(dataset: dict[str, Any], out: Path, *, force: bool = False) -> None:
    if out.is_symlink():
        raise InputError("dataset output directory must not be a symlink")
    out.mkdir(parents=True, exist_ok=True)
    expected_names = ("inputs.json", "gold.json", "manifest.json")
    if not force and any(
        (out / name).exists() or (out / name).is_symlink() for name in expected_names
    ):
        raise InputError(
            "dataset output already exists; use --force only when replacement is intended"
        )
    for name, payload in (("inputs.json", dataset["inputs"]), ("gold.json", dataset["gold"])):
        path = out / name
        if path.is_symlink() or path.is_dir():
            raise InputError(f"dataset output must be a regular file path: {name}")
        data = canonical_json(payload) + b"\n"
        if len(data) > MAX_DATA_BYTES:
            raise InputError(f"generated {name} exceeds the local size limit")
        temporary = path.with_name(path.name + ".tmp")
        if temporary.is_symlink():
            raise InputError(f"temporary dataset output must not be a symlink: {temporary.name}")
        temporary.write_bytes(data)
        temporary.replace(path)
    metadata = {
        key: dataset[key]
        for key in ("schema_version", "protocol", "seed", "groups_per_split", "dataset_sha256")
    }
    manifest_path = out / "manifest.json"
    manifest_temp = out / "manifest.json.tmp"
    if manifest_path.is_symlink() or manifest_temp.is_symlink() or manifest_path.is_dir():
        raise InputError("dataset manifest output must be a regular file path")
    manifest_temp.write_bytes(canonical_json(metadata) + b"\n")
    manifest_temp.replace(manifest_path)


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_DATA_BYTES:
        raise InputError(
            f"input must be a regular JSON file below {MAX_DATA_BYTES} bytes: {path.name}"
        )
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise InputError(f"cannot read valid JSON from {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise InputError(f"{path.name} must contain a JSON object")
    return value


def load_dataset(directory: Path) -> dict[str, Any]:
    inputs = _read_json(directory / "inputs.json")
    gold = _read_json(directory / "gold.json")
    manifest = _read_json(directory / "manifest.json")
    for payload, label in ((inputs, "inputs"), (gold, "gold")):
        if payload.get("schema_version") != 1 or payload.get("protocol") != PROTOCOL:
            raise InputError(f"unsupported {label} schema or protocol")
        if type(payload.get("seed")) is not int or payload["seed"] < 0:
            raise InputError(f"{label} seed must be a non-negative integer")
        if not isinstance(payload.get("cases"), list) or not payload["cases"]:
            raise InputError(f"{label} cases must be a non-empty list")
    input_ids: set[str] = set()
    groups_by_split: dict[str, set[str]] = defaultdict(set)
    inputs_by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    entities_by_split: dict[str, set[str]] = {"dev": set(), "eval": set()}
    fact_pattern = re.compile(r"^([\w-]+) --(r\d+)--> ([\w-]+)\.$")
    for row in inputs["cases"]:
        if not isinstance(row, dict):
            raise InputError("each input case must be an object")
        case_id, group_id, split = row.get("case_id"), row.get("group_id"), row.get("split")
        if not all(isinstance(value, str) and value for value in (case_id, group_id)):
            raise InputError("input case IDs must be non-empty strings")
        if split not in ("dev", "eval"):
            raise InputError(f"case {case_id} has an unsupported split")
        if case_id in input_ids:
            raise InputError(f"duplicate input case ID: {case_id}")
        input_ids.add(case_id)
        groups_by_split[split].add(group_id)
        inputs_by_group[group_id].append(row)
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise InputError(f"case {case_id} has no question")
        facts = row.get("facts")
        if (
            not isinstance(facts, list)
            or not facts
            or not all(isinstance(fact, str) and fact.strip() for fact in facts)
        ):
            raise InputError(f"case {case_id} facts must be non-empty strings")
        if any(key in row for key in ("answer", "gold", "support_path", "label")):
            raise InputError(f"input case {case_id} contains gold data")
        depth, noise = row.get("chain_depth"), row.get("decoy_paths")
        if type(depth) is not int or depth not in (2, 3, 4, 6):
            raise InputError(f"case {case_id} has an unsupported chain depth")
        if type(noise) is not int or noise not in (0, 1, 3, 7):
            raise InputError(f"case {case_id} has an unsupported decoy-path count")
        if len(facts) != depth + noise * (depth - 1) or any(
            not fact_pattern.fullmatch(fact) for fact in facts
        ):
            raise InputError(f"case {case_id} facts do not match its declared difficulty")
        relation_sequence = row.get("relation_sequence")
        if not isinstance(relation_sequence, list) or not all(
            isinstance(relation, str) and re.fullmatch(r"r\d+|r_missing", relation)
            for relation in relation_sequence
        ):
            raise InputError(f"case {case_id} has an invalid relation sequence")
        for fact in (*facts, row["question"]):
            entities_by_split[split].update(
                re.findall(r"\b(?:Start|Node|Target|Decoy)-[\w-]+\b", fact)
            )
    if groups_by_split["dev"] & groups_by_split["eval"]:
        raise InputError("source groups overlap across dev and eval splits")
    if entities_by_split["dev"] & entities_by_split["eval"]:
        raise InputError("entity IDs overlap across dev and eval splits")
    gold_by_id: dict[str, dict[str, Any]] = {}
    for row in gold["cases"]:
        if (
            not isinstance(row, dict)
            or not all(
                isinstance(row.get(key), str) and row[key]
                for key in ("case_id", "group_id", "answer")
            )
            or not isinstance(row.get("support_path"), list)
            or not all(isinstance(fact, str) for fact in row["support_path"])
        ):
            raise InputError("gold cases need IDs, an answer, and a string support_path list")
        if row["case_id"] in gold_by_id:
            raise InputError(f"duplicate gold case ID: {row['case_id']}")
        gold_by_id[row["case_id"]] = row
    if input_ids != set(gold_by_id):
        raise InputError("input and gold case IDs do not match")
    difficulty_counts: dict[str, dict[tuple[int, int], int]] = {
        "dev": defaultdict(int),
        "eval": defaultdict(int),
    }
    for group_id, members in inputs_by_group.items():
        if len(members) != 2:
            raise InputError(f"source group {group_id} must contain exactly two paired cases")
        first, second = members
        if (
            first["facts"] != second["facts"]
            or first["split"] != second["split"]
            or first["chain_depth"] != second["chain_depth"]
            or first["decoy_paths"] != second["decoy_paths"]
        ):
            raise InputError(
                f"paired cases in source group {group_id} must share evidence and difficulty"
            )
        if any(gold_by_id[row["case_id"]]["group_id"] != group_id for row in members):
            raise InputError(f"input and gold group IDs differ for {group_id}")
        answerable = [row for row in members if gold_by_id[row["case_id"]]["answer"] != ABSTAIN]
        missing = [row for row in members if gold_by_id[row["case_id"]]["answer"] == ABSTAIN]
        if len(answerable) != 1 or len(missing) != 1:
            raise InputError(
                f"source group {group_id} needs one path query and one missing-step query"
            )
        present, absent = answerable[0], missing[0]
        depth = present["chain_depth"]
        expected_relations = [f"r{index}" for index in range(depth)]
        if present["relation_sequence"] != expected_relations:
            raise InputError(f"answerable query in {group_id} has an invalid relation sequence")
        if absent["relation_sequence"] != [*present["relation_sequence"], "r_missing"]:
            raise InputError(
                f"missing-step query in {group_id} does not add exactly one absent relation"
            )
        start_match = re.search(r"Start at (Start-[\w-]+)\.", present["question"])
        if not start_match:
            raise InputError(f"answerable query in {group_id} has no valid start node")
        start = start_match.group(1)
        expected_question = (
            f"Start at {start}. Follow these relations in order: "
            f"{', '.join(expected_relations)}. Which target node do you reach? "
            "Return its exact ID."
        )
        expected_missing_question = (
            f"Start at {start}. Follow these relations in order: "
            f"{', '.join((*expected_relations, 'r_missing'))}. Which target node do you reach? "
            f"If no path exists, answer exactly {ABSTAIN}."
        )
        if (
            present["question"] != expected_question
            or absent["question"] != expected_missing_question
        ):
            raise InputError(
                f"questions in source group {group_id} do not match its relation sequence"
            )
        edges: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
        for fact in present["facts"]:
            match = fact_pattern.fullmatch(fact)
            assert match is not None
            edges[(match.group(1), match.group(2))].append((match.group(3), fact))
        full_path_count, current, support_path = _follow_relations(
            start, present["relation_sequence"], edges
        )
        if full_path_count != 1 or current is None or support_path is None:
            raise InputError(f"answerable query in {group_id} does not have exactly one full path")
        present_gold = gold_by_id[present["case_id"]]
        if current != present_gold["answer"] or not current.startswith("Target-"):
            raise InputError(f"gold answer in {group_id} does not match the graph path")
        if present_gold["support_path"] != support_path:
            raise InputError(f"gold support path in {group_id} does not match the graph")
        group_number = int(start.removeprefix("Start-"))
        expected_facts = Counter(support_path)
        for branch_index in range(present["decoy_paths"]):
            branch_nodes = [start]
            branch_nodes.extend(
                f"Decoy-{group_number:05d}-{branch_index:02d}-{node_index:02d}"
                for node_index in range(1, depth)
            )
            for relation_index, relation in enumerate(expected_relations[:-1]):
                expected_facts[
                    f"{branch_nodes[relation_index]} --{relation}--> "
                    f"{branch_nodes[relation_index + 1]}."
                ] += 1
        if Counter(present["facts"]) != expected_facts:
            raise InputError(f"facts in source group {group_id} do not match its declared branches")
        missing_path_count, _, _ = _follow_relations(start, absent["relation_sequence"], edges)
        if missing_path_count:
            raise InputError(f"missing-step query in {group_id} has a supported path")
        absent_gold = gold_by_id[absent["case_id"]]
        if absent_gold["answer"] != ABSTAIN or absent_gold["support_path"]:
            raise InputError(f"missing-step gold in {group_id} must require abstention")
        difficulty_counts[present["split"]][(depth, present["decoy_paths"])] += 1
    recalculated = sha256(canonical_json(inputs) + b"\n" + canonical_json(gold))
    if inputs["seed"] != gold["seed"] or manifest.get("seed") != inputs["seed"]:
        raise InputError("input, gold, and manifest seeds do not match")
    if manifest.get("schema_version") != 1 or manifest.get("protocol") != PROTOCOL:
        raise InputError("unsupported dataset manifest schema or protocol")
    groups_per_split = manifest.get("groups_per_split")
    if (
        type(groups_per_split) is not int
        or not 16 <= groups_per_split <= 256
        or groups_per_split % 16
    ):
        raise InputError("manifest groups_per_split must be a multiple of 16 from 16 to 256")
    if any(len(groups_by_split[name]) != groups_per_split for name in ("dev", "eval")):
        raise InputError("manifest group counts do not match the input splits")
    expected_per_cell = groups_per_split // 16
    if any(
        difficulty_counts[split][(depth, noise)] != expected_per_cell
        for split in ("dev", "eval")
        for depth in (2, 3, 4, 6)
        for noise in (0, 1, 3, 7)
    ):
        raise InputError("dataset difficulty cells are incomplete or unbalanced")
    if manifest.get("dataset_sha256") != recalculated:
        raise InputError("dataset digest does not match its input and gold files")
    return {"inputs": inputs, "gold": gold, "dataset_sha256": recalculated, "manifest": manifest}


def validate_loopback_endpoint(endpoint: str) -> str:
    if not isinstance(endpoint, str) or len(endpoint) > 512:
        raise InputError("Ollama endpoint must be a short URL")
    try:
        parsed = urllib.parse.urlsplit(endpoint)
        port = parsed.port
    except ValueError as exc:
        raise InputError("Ollama endpoint has an invalid port") from exc
    if parsed.scheme != "http" or parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise InputError("Ollama endpoint must use HTTP on localhost, 127.0.0.1, or ::1")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise InputError("Ollama endpoint must not contain credentials, query, or fragment")
    if port is not None and not 1 <= port <= 65535:
        raise InputError("Ollama endpoint port is invalid")
    if parsed.path not in ("", "/", "/api"):
        raise InputError("Ollama endpoint path must be empty, /, or /api")
    host = "[::1]" if parsed.hostname == "::1" else parsed.hostname
    if parsed.hostname == "localhost":
        try:
            addresses = {
                ipaddress.ip_address(record[4][0])
                for record in socket.getaddrinfo("localhost", port or 11434)
            }
        except (OSError, ValueError) as exc:
            raise InputError("localhost did not resolve to a valid loopback address") from exc
        if not addresses or any(not address.is_loopback for address in addresses):
            raise InputError("localhost must resolve only to loopback addresses")
    return f"http://{host}{':' + str(port) if port else ':11434'}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        return None


def ollama_chat(
    endpoint: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    timeout_seconds: float = 120.0,
    max_output_tokens: int = 128,
    think: bool | None = False,
    temperature: float = 0.0,
    seed: int = 20270101,
) -> dict[str, Any]:
    base = validate_loopback_endpoint(endpoint)
    if not isinstance(model, str) or not model.strip() or len(model) > 256:
        raise InputError("model must be a non-empty name below 257 characters")
    if not math.isfinite(timeout_seconds) or not 1 <= timeout_seconds <= 600:
        raise InputError("timeout_seconds must be from 1 to 600")
    if type(max_output_tokens) is not int or not 1 <= max_output_tokens <= 2048:
        raise InputError("max_output_tokens must be from 1 to 2048")
    if think is not None and type(think) is not bool:
        raise InputError("think must be true, false, or automatic")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or not 0 <= temperature <= 2
    ):
        raise InputError("temperature must be a finite number from 0 to 2")
    if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise InputError("seed must be an integer from 0 to 2147483647")
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "format": "json",
        "keep_alive": "30m",
        "options": {
            "temperature": temperature,
            "seed": seed,
            "num_predict": max_output_tokens,
            "num_ctx": CONTEXT_LENGTH,
        },
    }
    if think is not None:
        payload["think"] = think
    body = canonical_json(payload)
    if len(body) > MAX_DATA_BYTES:
        raise InputError("Ollama request exceeds the local size limit")
    request = urllib.request.Request(
        base + "/api/chat", data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    opener = urllib.request.build_opener(_NoRedirect())
    try:
        with opener.open(request, timeout=timeout_seconds) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise InputError(f"Ollama returned HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise InputError(f"cannot reach local Ollama endpoint: {type(exc).__name__}") from exc
    if len(raw) > MAX_RESPONSE_BYTES:
        raise InputError("Ollama response exceeds the local size limit")
    try:
        result = json.loads(raw)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise InputError("Ollama returned invalid JSON") from exc
    message = result.get("message") if isinstance(result, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise InputError("Ollama response has no string message.content")
    timings = {}
    for field in (
        "total_duration",
        "load_duration",
        "prompt_eval_count",
        "prompt_eval_duration",
        "eval_count",
        "eval_duration",
    ):
        value = result.get(field)
        if type(value) is int and value >= 0:
            timings[field] = value
    return {"content": content, "content_sha256": sha256(content.encode()), "timings": timings}


def ollama_metadata(endpoint: str, model: str, *, timeout_seconds: float = 10.0) -> dict[str, Any]:
    base = validate_loopback_endpoint(endpoint)
    opener = urllib.request.build_opener(_NoRedirect())
    try:
        with opener.open(base + "/api/version", timeout=timeout_seconds) as response:
            version_raw = response.read(4097)
        request = urllib.request.Request(base + "/api/tags", headers={"Accept": "application/json"})
        with opener.open(request, timeout=timeout_seconds) as response:
            tags_raw = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise InputError(f"Ollama metadata request returned HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise InputError(f"cannot read local Ollama metadata: {type(exc).__name__}") from exc
    if len(version_raw) > 4096 or len(tags_raw) > MAX_RESPONSE_BYTES:
        raise InputError("Ollama metadata exceeds the local size limit")
    try:
        version_value = json.loads(version_raw)
        tags_value = json.loads(tags_raw)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise InputError("Ollama returned invalid metadata JSON") from exc
    version = version_value.get("version") if isinstance(version_value, dict) else None
    models = tags_value.get("models") if isinstance(tags_value, dict) else None
    if not isinstance(version, str) or not isinstance(models, list):
        raise InputError("Ollama metadata has an invalid version or model list")
    matches = [row for row in models if isinstance(row, dict) and row.get("name") == model]
    if len(matches) != 1:
        raise InputError(f"Ollama must list exactly one installed model named {model!r}")
    model_row = matches[0]
    digest = model_row.get("digest")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        raise InputError("Ollama did not provide a valid SHA-256 model digest")
    details = model_row.get("details") if isinstance(model_row.get("details"), dict) else {}
    return {
        "ollama_version": version,
        "model_digest": digest.lower(),
        "model_size_bytes": model_row.get("size") if type(model_row.get("size")) is int else None,
        "model_family": details.get("family") if isinstance(details.get("family"), str) else None,
        "model_parameter_size": details.get("parameter_size")
        if isinstance(details.get("parameter_size"), str)
        else None,
        "model_quantization": details.get("quantization_level")
        if isinstance(details.get("quantization_level"), str)
        else None,
    }


def ollama_process_state(
    endpoint: str, model: str, *, timeout_seconds: float = 5.0
) -> dict[str, Any] | None:
    base = validate_loopback_endpoint(endpoint)
    opener = urllib.request.build_opener(_NoRedirect())
    try:
        with opener.open(base + "/api/ps", timeout=timeout_seconds) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            return None
        payload = json.loads(raw)
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        TimeoutError,
        OSError,
        UnicodeError,
        json.JSONDecodeError,
        RecursionError,
    ):
        return None
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return None
    row = next(
        (item for item in models if isinstance(item, dict) and item.get("name") == model), None
    )
    if row is None:
        return None
    return {
        "loaded_model_size_bytes": row.get("size") if type(row.get("size")) is int else None,
        "loaded_model_vram_bytes": row.get("size_vram")
        if type(row.get("size_vram")) is int
        else None,
        "loaded_context_length": row.get("context_length")
        if type(row.get("context_length")) is int
        else None,
    }


def normalize_answer(answer: str) -> str:
    value = unicodedata.normalize("NFKC", answer).casefold().strip()
    value = re.sub(r"[\s\t\r\n]+", " ", value)
    return value.strip(" .!?,;:\"'`")


def parse_answer(content: str) -> tuple[str | None, str | None]:
    try:
        value = json.loads(content)
    except (json.JSONDecodeError, RecursionError):
        return None, "invalid_json"
    if not isinstance(value, dict) or set(value) != {"answer"}:
        return None, "invalid_shape"
    answer = value["answer"]
    if not isinstance(answer, str) or not answer.strip() or len(answer) > 256:
        return None, "invalid_answer"
    return answer.strip(), None


def make_prompt(case: dict[str, Any]) -> list[dict[str, str]]:
    facts = "\n".join(f"- {fact}" for fact in case["facts"])
    user = (
        "Use only the facts below. Follow each relationship in order. "
        f"If the requested fact is not supported, answer exactly {ABSTAIN}. "
        'Return only JSON with one string field: {"answer":"..."}.\n\n'
        f"Facts:\n{facts}\n\nQuestion: {case['question']}"
    )
    return [
        {
            "role": "system",
            "content": "Answer the question from the supplied facts. Do not add explanations.",
        },
        {"role": "user", "content": user},
    ]


def run_model(
    dataset: dict[str, Any],
    *,
    model: str,
    endpoint: str = "http://127.0.0.1:11434",
    split: str = "eval",
    warmups: int = 2,
    max_output_tokens: int = 128,
    think: bool | None = False,
    temperature: float = 0.0,
    seed: int = 20270101,
    fixture: bool = False,
) -> dict[str, Any]:
    if split not in ("dev", "eval"):
        raise InputError("split must be dev or eval")
    if type(warmups) is not int or not 0 <= warmups <= 10:
        raise InputError("warmups must be an integer from 0 to 10")
    if not isinstance(model, str) or not model.strip() or len(model) > 256:
        raise InputError("model must be a non-empty name below 257 characters")
    if type(max_output_tokens) is not int or not 1 <= max_output_tokens <= 2048:
        raise InputError("max_output_tokens must be from 1 to 2048")
    if think is not None and type(think) is not bool:
        raise InputError("think must be true, false, or automatic")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or not 0 <= temperature <= 2
    ):
        raise InputError("temperature must be a finite number from 0 to 2")
    if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise InputError("seed must be an integer from 0 to 2147483647")
    if not fixture:
        endpoint = validate_loopback_endpoint(endpoint)
        metadata = ollama_metadata(endpoint, model)
    else:
        metadata = {
            "ollama_version": None,
            "model_digest": None,
            "model_size_bytes": None,
            "model_family": None,
            "model_parameter_size": None,
            "model_quantization": None,
        }
    gold_by_id = {row["case_id"]: row for row in dataset["gold"]["cases"]}
    cases = [row for row in dataset["inputs"]["cases"] if row["split"] == split]
    if not cases:
        raise InputError(f"dataset has no {split} cases")
    for index in range(warmups):
        warmup_case = cases[index % len(cases)]
        if not fixture:
            ollama_chat(
                endpoint,
                model,
                make_prompt(warmup_case),
                max_output_tokens=max_output_tokens,
                think=think,
                temperature=temperature,
                seed=seed,
            )
    started_at = datetime.now(UTC).isoformat()
    run_started_ns = time.perf_counter_ns()
    rows = []
    for case in cases:
        start = time.perf_counter_ns()
        request_error = None
        if fixture:
            answer = gold_by_id[case["case_id"]]["answer"]
            content = json.dumps({"answer": answer})
            timings = {}
            content_hash = sha256(content.encode())
        else:
            try:
                response = ollama_chat(
                    endpoint,
                    model,
                    make_prompt(case),
                    max_output_tokens=max_output_tokens,
                    think=think,
                    temperature=temperature,
                    seed=seed,
                )
                content = response["content"]
                timings = response["timings"]
                content_hash = response["content_sha256"]
            except InputError as exc:
                content = ""
                timings = {}
                content_hash = None
                request_error = type(exc).__name__
        elapsed_ns = max(0, time.perf_counter_ns() - start)
        predicted, error = parse_answer(content)
        if request_error is not None:
            error = "request_error"
        expected = gold_by_id[case["case_id"]]["answer"]
        correct = error is None and normalize_answer(predicted or "") == normalize_answer(expected)
        rows.append(
            {
                "case_id": case["case_id"],
                "group_id": case["group_id"],
                "split": split,
                "chain_depth": case["chain_depth"],
                "decoy_paths": case["decoy_paths"],
                "answerable": expected != ABSTAIN,
                "correct": correct,
                "abstained": predicted is not None
                and normalize_answer(predicted) == normalize_answer(ABSTAIN),
                "prediction": predicted,
                "parse_error": error,
                "request_error": request_error,
                "response_sha256": content_hash,
                "prompt_sha256": sha256(canonical_json(make_prompt(case))),
                "client_elapsed_ns": elapsed_ns,
                "prompt_eval_count": timings.get("prompt_eval_count"),
                "prompt_eval_duration": timings.get("prompt_eval_duration"),
                "eval_count": timings.get("eval_count"),
                "eval_duration": timings.get("eval_duration"),
            }
        )
    memory = None if fixture else ollama_process_state(endpoint, model)
    return {
        "schema_version": 1,
        "protocol": PROTOCOL,
        "dataset_sha256": dataset["dataset_sha256"],
        "model": model,
        "backend": "fixture" if fixture else "ollama-loopback",
        "endpoint": "fixture" if fixture else endpoint,
        "runtime": {
            **metadata,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "memory": memory,
        "started_at": started_at,
        "client_wall_time_ns": max(0, time.perf_counter_ns() - run_started_ns),
        "split": split,
        "warmups": warmups,
        "max_output_tokens": max_output_tokens,
        "context_length": CONTEXT_LENGTH,
        "temperature": temperature,
        "seed": seed,
        "thinking_mode": "automatic" if think is None else "enabled" if think else "disabled",
        "case_count": len(rows),
        "rows": rows,
        "privacy": "Synthetic case IDs and response hashes only. Raw prompts, answers, and model text are not stored.",
    }


def _bootstrap_delta(
    groups_a: dict[str, float], groups_b: dict[str, float], *, seed: int, draws: int = 4000
) -> dict[str, Any]:
    shared = sorted(set(groups_a) & set(groups_b))
    if len(shared) < 10:
        return {
            "groups": len(shared),
            "mean_delta_a_minus_b": None,
            "ci95": None,
            "reason": "fewer than 10 paired source groups",
        }
    deltas = [groups_a[group] - groups_b[group] for group in shared]
    estimate = sum(deltas) / len(deltas)
    rng = random.Random(seed)
    samples = []
    for _ in range(draws):
        samples.append(sum(deltas[rng.randrange(len(deltas))] for _ in deltas) / len(deltas))
    samples.sort()
    low = samples[int(0.025 * (draws - 1))]
    high = samples[int(0.975 * (draws - 1))]
    return {
        "groups": len(shared),
        "mean_delta_a_minus_b": estimate,
        "ci95": [low, high],
        "method": "paired source-group percentile bootstrap",
        "seed": seed,
        "draws": draws,
    }


def score_run(dataset: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(run, dict):
        raise InputError("run must be a JSON object")
    if run.get("protocol") != PROTOCOL:
        raise InputError("run protocol does not match the dataset protocol")
    if not isinstance(run.get("model"), str) or not run["model"].strip():
        raise InputError("run model must be a non-empty string")
    if not isinstance(run.get("backend"), str) or not run["backend"].strip():
        raise InputError("run backend must be a non-empty string")
    if run.get("split") not in ("dev", "eval"):
        raise InputError("run split must be dev or eval")
    if run.get("dataset_sha256") != dataset.get("dataset_sha256"):
        raise InputError("run dataset digest does not match the dataset")
    temperature = run.get("temperature", 0.0)
    if temperature is None:
        temperature = 0.0
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or not 0 <= temperature <= 2
    ):
        raise InputError("run temperature must be a finite number from 0 to 2")
    inference_seed = run.get("seed", 20270101)
    if inference_seed is None:
        inference_seed = 20270101
    if type(inference_seed) is not int or not 0 <= inference_seed <= 2**31 - 1:
        raise InputError("run seed must be an integer from 0 to 2147483647")
    gold_by_id = {row["case_id"]: row for row in dataset["gold"]["cases"]}
    expected = {
        row["case_id"] for row in dataset["inputs"]["cases"] if row["split"] == run.get("split")
    }
    rows = run.get("rows")
    if (
        not isinstance(rows, list)
        or {row.get("case_id") for row in rows if isinstance(row, dict)} != expected
        or len(rows) != len(expected)
    ):
        raise InputError("run must contain one result for every case in its split")
    group_values: dict[str, list[float]] = defaultdict(list)
    answerable_group_values: dict[str, list[float]] = defaultdict(list)
    abstention_group_values: dict[str, list[float]] = defaultdict(list)
    slice_values: dict[tuple[int, int], list[tuple[bool, bool]]] = defaultdict(list)
    input_by_id = {row["case_id"]: row for row in dataset["inputs"]["cases"]}
    correct = 0
    answerable_total = answerable_correct = abstention_total = abstention_correct = invalid = 0
    for row in rows:
        if not isinstance(row, dict) or row["case_id"] not in gold_by_id:
            raise InputError("run contains an unknown case")
        gold = gold_by_id[row["case_id"]]
        if row.get("group_id") != gold["group_id"]:
            raise InputError("run group ID does not match gold data")
        if "prediction" not in row:
            raise InputError("run prediction field is required")
        prediction = row["prediction"]
        if prediction is not None and not isinstance(prediction, str):
            raise InputError("run prediction must be a string or null")
        if row.get("parse_error") is not None and not isinstance(row["parse_error"], str):
            raise InputError("run parse_error must be a string or null")
        elapsed = row.get("client_elapsed_ns")
        if type(elapsed) is not int or elapsed < 0:
            raise InputError("run client_elapsed_ns must be a non-negative integer")
        is_correct = prediction is not None and normalize_answer(prediction) == normalize_answer(
            gold["answer"]
        )
        correct += is_correct
        if gold["answer"] == ABSTAIN:
            abstention_total += 1
            abstention_correct += is_correct
        else:
            answerable_total += 1
            answerable_correct += is_correct
        invalid += row.get("parse_error") is not None
        group_values[gold["group_id"]].append(float(is_correct))
        metric_groups = (
            answerable_group_values if gold["answer"] != ABSTAIN else abstention_group_values
        )
        metric_groups[gold["group_id"]].append(float(is_correct))
        input_row = input_by_id[row["case_id"]]
        slice_values[(input_row["chain_depth"], input_row["decoy_paths"])].append(
            (gold["answer"] != ABSTAIN, is_correct)
        )
    metrics = {
        "case_count": len(rows),
        "accuracy": correct / len(rows) if rows else None,
        "answerable_accuracy": answerable_correct / answerable_total if answerable_total else None,
        "correct_abstention_rate": abstention_correct / abstention_total
        if abstention_total
        else None,
        "invalid_response_rate": invalid / len(rows) if rows else None,
        "request_error_count": sum(row.get("request_error") is not None for row in rows),
        "output_tokens_measured": sum(
            type(row.get("eval_count")) is int
            and type(row.get("eval_duration")) is int
            and row["eval_duration"] > 0
            for row in rows
        ),
        "mean_output_tokens": (
            sum(row["eval_count"] for row in rows if type(row.get("eval_count")) is int)
            / sum(type(row.get("eval_count")) is int for row in rows)
            if any(type(row.get("eval_count")) is int for row in rows)
            else None
        ),
        "generated_tokens_per_second": (
            sum(
                row["eval_count"]
                for row in rows
                if type(row.get("eval_count")) is int
                and type(row.get("eval_duration")) is int
                and row["eval_duration"] > 0
            )
            / (
                sum(
                    row["eval_duration"]
                    for row in rows
                    if type(row.get("eval_count")) is int
                    and type(row.get("eval_duration")) is int
                    and row["eval_duration"] > 0
                )
                / 1e9
            )
            if any(
                type(row.get("eval_count")) is int
                and type(row.get("eval_duration")) is int
                and row["eval_duration"] > 0
                for row in rows
            )
            else None
        ),
        "mean_client_elapsed_ms": sum(row["client_elapsed_ns"] for row in rows) / len(rows) / 1e6
        if rows
        else None,
        "groups": len(group_values),
    }
    slices = {}
    for (depth, distractors), observations in sorted(slice_values.items()):
        answered = [correct for answerable, correct in observations if answerable]
        withheld = [correct for answerable, correct in observations if not answerable]
        slices[f"depth-{depth}/decoys-{distractors}"] = {
            "case_count": len(observations),
            "accuracy": sum(correct for _, correct in observations) / len(observations),
            "answerable_accuracy": sum(answered) / len(answered) if answered else None,
            "correct_abstention_rate": sum(withheld) / len(withheld) if withheld else None,
        }
    return {
        "schema_version": 1,
        "protocol": PROTOCOL,
        "dataset_sha256": dataset["dataset_sha256"],
        "model": run["model"],
        "split": run["split"],
        "backend": run["backend"],
        "runtime": run.get("runtime", {}),
        "memory": run.get("memory"),
        "inference": {
            "thinking_mode": run.get("thinking_mode", "automatic"),
            "warmups": run.get("warmups", 2),
            "max_output_tokens": run.get("max_output_tokens"),
            "context_length": run.get("context_length", CONTEXT_LENGTH),
            "temperature": temperature,
            "seed": inference_seed,
        },
        "metrics": metrics,
        "slices": slices,
        "group_accuracy": {
            key: sum(values) / len(values) for key, values in sorted(group_values.items())
        },
        "group_answerable_accuracy": {
            key: sum(values) / len(values)
            for key, values in sorted(answerable_group_values.items())
        },
        "group_correct_abstention_rate": {
            key: sum(values) / len(values)
            for key, values in sorted(abstention_group_values.items())
        },
    }


def compare_runs(
    dataset: dict[str, Any], first: dict[str, Any], second: dict[str, Any], *, seed: int = 42
) -> dict[str, Any]:
    if (
        first.get("dataset_sha256") != second.get("dataset_sha256")
        or first.get("dataset_sha256") != dataset["dataset_sha256"]
    ):
        raise InputError("comparison runs must use the same dataset digest")
    if first.get("split") != second.get("split"):
        raise InputError("comparison runs must use the same split")
    a = score_run(dataset, first)
    b = score_run(dataset, second)
    for setting in (
        "thinking_mode",
        "warmups",
        "max_output_tokens",
        "context_length",
        "temperature",
        "seed",
    ):
        if a["inference"].get(setting) != b["inference"].get(setting):
            raise InputError(
                f"comparison runs must use the same {setting.replace('_', ' ')} setting"
            )
    return {
        "schema_version": 1,
        "protocol": PROTOCOL,
        "dataset_sha256": dataset["dataset_sha256"],
        "split": first["split"],
        "first": a,
        "second": b,
        "accuracy_delta": _bootstrap_delta(a["group_accuracy"], b["group_accuracy"], seed=seed),
        "answerable_accuracy_delta": _bootstrap_delta(
            a["group_answerable_accuracy"], b["group_answerable_accuracy"], seed=seed
        ),
        "correct_abstention_rate_delta": _bootstrap_delta(
            a["group_correct_abstention_rate"],
            b["group_correct_abstention_rate"],
            seed=seed,
        ),
        "limits": [
            "This synthetic evidence task does not establish general reasoning or factuality.",
            "A single local-device run is descriptive and does not establish performance on other hardware.",
            "The benchmark does not reproduce model training or attribute a result to one architectural mechanism.",
            "Models can use different chat templates and quantizations, so this is not a controlled architecture ablation.",
            "The default difficulty slices contain five source groups each and are descriptive, not precise estimates.",
        ],
    }
