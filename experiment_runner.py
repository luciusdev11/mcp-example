"""Run the MCP Round 2 experiment and write English result artifacts."""

from __future__ import annotations

import asyncio
import csv
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from html import escape as html_escape
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters, types
from mcp.client.stdio import stdio_client


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
LOG_DIR = PROJECT_DIR / "logs"
RESULT_DIR = PROJECT_DIR / "results"
SERVER_ERROR_LOG = sys.__stderr__ if sys.__stderr__ is not None else sys.stderr

CONFIGS: list[dict[str, Any]] = [
    {
        "config_id": "A",
        "name": "baseline_contains",
        "match_mode": "contains",
        "case_sensitive": False,
        "limit": 5,
        "available_only": False,
        "prompt_tone": "concise",
        "prompt_max_items": 3,
    },
    {
        "config_id": "B",
        "name": "exact_lookup",
        "match_mode": "exact",
        "case_sensitive": False,
        "limit": 5,
        "available_only": False,
        "prompt_tone": "concise",
        "prompt_max_items": 3,
    },
    {
        "config_id": "C",
        "name": "available_only",
        "match_mode": "contains",
        "case_sensitive": False,
        "limit": 5,
        "available_only": True,
        "prompt_tone": "concise",
        "prompt_max_items": 3,
    },
    {
        "config_id": "D",
        "name": "limited_results",
        "match_mode": "contains",
        "case_sensitive": False,
        "limit": 2,
        "available_only": False,
        "prompt_tone": "concise",
        "prompt_max_items": 3,
    },
    {
        "config_id": "E",
        "name": "case_sensitive_detailed_prompt",
        "match_mode": "contains",
        "case_sensitive": True,
        "limit": 5,
        "available_only": False,
        "prompt_tone": "detailed",
        "prompt_max_items": 5,
    },
]

CONFIG_NOTES = {
    "A": "Balanced partial matching baseline",
    "B": "Strict exact matching; partial queries may fail",
    "C": "Availability filter; safer results can reduce recall",
    "D": "Small limit; shorter output can reduce recall",
    "E": "Case-sensitive Tool with detailed Prompt output",
}


def load_cases(filename: str) -> list[dict[str, Any]]:
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))


def extract_tool_payload(result: Any) -> dict[str, Any]:
    """Extract structured Tool data with a TextContent fallback."""
    structured_content = getattr(result, "structured_content", None)
    if isinstance(structured_content, dict):
        return structured_content
    for content in getattr(result, "content", []):
        if isinstance(content, types.TextContent):
            return json.loads(content.text)
    raise RuntimeError("The MCP Tool returned no readable payload.")


def json_text(value: Any, limit: int = 500) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def base_record(phase: str, config: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    return {
        "phase": phase,
        "config_id": config["config_id"],
        "config_name": config["name"],
        "case_id": case["id"],
        "kind": case["kind"],
        "status": "FAIL",
        "score": 0,
        "exact_match": False,
        "precision": 0.0,
        "recall": 0.0,
        "latency_ms": 0.0,
        "returned_count": 0,
        "expected_count": len(case.get("expected_ids", [])),
        "returned_ids": "",
        "expected_ids": ",".join(case.get("expected_ids", [])),
        "output_excerpt": "",
        "error": "",
    }


def score_ids(returned_ids: list[str], expected_ids: list[str]) -> tuple[bool, float, float]:
    returned = set(returned_ids)
    expected = set(expected_ids)
    overlap = len(returned & expected)
    precision = overlap / len(returned) if returned else (1.0 if not expected else 0.0)
    recall = overlap / len(expected) if expected else (1.0 if not returned else 0.0)
    exact = returned_ids == expected_ids
    return exact, precision, recall


async def run_tool_case(client: Client, phase: str, config: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    record = base_record(phase, config, case)
    request = {
        "title": case.get("title", ""),
        "author": case.get("author", ""),
        "genre": case.get("genre", ""),
        "published_year": str(case.get("published_year", "")),
        "match_mode": config["match_mode"],
        "case_sensitive": config["case_sensitive"],
        "limit": config["limit"],
        "available_only": config["available_only"],
    }
    started = time.perf_counter()
    try:
        result = await client.call_tool("search_books", request)
        record["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
        payload = extract_tool_payload(result)
        returned_ids = [book["id"] for book in payload.get("books", [])]
        expected_ids = case.get("expected_ids", [])
        expected_error = bool(case.get("expected_error", False))
        if expected_error:
            exact = "error" in payload
            precision = 1.0 if exact else 0.0
            recall = 1.0 if exact else 0.0
        else:
            exact, precision, recall = score_ids(returned_ids, expected_ids)
        record.update(
            {
                "status": "PASS" if exact else "FAIL",
                "score": int(exact),
                "exact_match": exact,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "returned_count": len(returned_ids),
                "returned_ids": ",".join(returned_ids),
                "output_excerpt": json_text(payload),
            }
        )
    except Exception as exc:  # noqa: BLE001 - the experiment records failures by design.
        record["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


async def run_resource_case(client: Client, phase: str, config: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    record = base_record(phase, config, case)
    uri = f"library://books/{case['book_id']}"
    started = time.perf_counter()
    try:
        result = await client.read_resource(uri)
        record["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
        payload = json.loads(result.contents[0].text)
        has_error = "error" in payload
        expected_error = bool(case.get("expected_error", False))
        passed = has_error == expected_error and (
            expected_error or payload.get("id") == case.get("expected_id")
        )
        record.update(
            {
                "status": "PASS" if passed else "FAIL",
                "score": int(passed),
                "exact_match": passed,
                "precision": 1.0 if passed else 0.0,
                "recall": 1.0 if passed else 0.0,
                "returned_count": 0 if has_error else 1,
                "returned_ids": "ERROR" if has_error else str(payload.get("id", "")),
                "expected_ids": "ERROR" if expected_error else str(case.get("expected_id", "")),
                "output_excerpt": json_text(payload),
            }
        )
    except Exception as exc:  # noqa: BLE001 - the experiment records failures by design.
        record["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


async def run_prompt_case(client: Client, phase: str, config: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    record = base_record(phase, config, case)
    arguments = {
        "genre": case.get("genre", ""),
        "author": case.get("author", ""),
        "published_year": str(case.get("published_year", "")),
        "max_items": str(config["prompt_max_items"]),
        "tone": config["prompt_tone"],
    }
    started = time.perf_counter()
    try:
        result = await client.get_prompt("recommend_books", arguments=arguments)
        record["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
        messages = [message.content.text for message in result.messages]
        output = "\n".join(messages)
        expected_max = case["max_items"]
        expected_tone = case["tone"]
        expected_filters = [
            str(case[key])
            for key in ("genre", "author", "published_year")
            if str(case.get(key, "")).strip()
        ]
        passed = (
            all(filter_value in output for filter_value in expected_filters)
            and f"up to {expected_max}" in output
            and expected_tone in output
        )
        record.update(
            {
                "status": "PASS" if passed else "FAIL",
                "score": int(passed),
                "exact_match": passed,
                "precision": 1.0 if passed else 0.0,
                "recall": 1.0 if passed else 0.0,
                "returned_count": 1,
                "output_excerpt": output,
            }
        )
    except Exception as exc:  # noqa: BLE001 - the experiment records failures by design.
        record["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


@asynccontextmanager
async def open_session():
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["stdio_server.py"],
        cwd=str(PROJECT_DIR),
        env=dict(os.environ),
    )
    async with Client(stdio_client(server_params, errlog=SERVER_ERROR_LOG)) as client:
        yield client


async def run_phase(phase: str, cases: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    all_records: list[dict[str, Any]] = []
    discovered: dict[str, list[str]] = {}
    for config in CONFIGS:
        async with open_session() as client:
            tools = await client.list_tools()
            discovered[config["config_id"]] = [tool.name for tool in tools.tools]
            for case in cases:
                if case["kind"] == "tool":
                    record = await run_tool_case(client, phase, config, case)
                elif case["kind"] == "resource":
                    record = await run_resource_case(client, phase, config, case)
                elif case["kind"] == "prompt":
                    record = await run_prompt_case(client, phase, config, case)
                else:
                    raise ValueError(f"Unknown case kind: {case['kind']}")
                all_records.append(record)
    return all_records, discovered


def write_csv(path: Path, records: list[dict[str, Any]]):
    fields = [
        "phase",
        "config_id",
        "config_name",
        "case_id",
        "kind",
        "status",
        "score",
        "exact_match",
        "precision",
        "recall",
        "latency_ms",
        "returned_count",
        "expected_count",
        "returned_ids",
        "expected_ids",
        "output_excerpt",
        "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def aggregate(records: list[dict[str, Any]], phase: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for config in CONFIGS:
        selected = [row for row in records if row["config_id"] == config["config_id"]]
        tool_rows = [row for row in selected if row["kind"] == "tool"]
        rows.append(
            {
                "phase": phase,
                "config_id": config["config_id"],
                "config_name": config["name"],
                "case_count": len(selected),
                "passed": sum(row["score"] for row in selected),
                "pass_rate": round(sum(row["score"] for row in selected) / len(selected), 4),
                "tool_exact_rate": round(sum(row["exact_match"] for row in tool_rows) / len(tool_rows), 4) if tool_rows else 0.0,
                "mean_precision": round(sum(row["precision"] for row in selected) / len(selected), 4),
                "mean_recall": round(sum(row["recall"] for row in selected) / len(selected), 4),
                "mean_latency_ms": round(sum(row["latency_ms"] for row in selected) / len(selected), 3),
            }
        )
    return rows


def write_summary_csv(path: Path, rows: list[dict[str, Any]]):
    fields = [
        "phase",
        "config_id",
        "config_name",
        "case_count",
        "passed",
        "pass_rate",
        "tool_exact_rate",
        "mean_precision",
        "mean_recall",
        "mean_latency_ms",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_comparison_csv(path: Path, rows: list[dict[str, Any]]):
    fields = [
        "config_id",
        "config_name",
        "parameters",
        "training_rank",
        "test_rank",
        "training_pass_rate",
        "test_pass_rate",
        "training_mean_recall",
        "test_mean_recall",
        "training_mean_latency_ms",
        "test_mean_latency_ms",
        "pass_rate_delta",
        "recall_delta",
        "latency_delta_ms",
        "selected_from_training",
        "recommendation",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def config_parameters(config: dict[str, Any]) -> str:
    """Return a compact, presentation-friendly description of a configuration."""
    return (
        f"match={config['match_mode']}; "
        f"case_sensitive={str(config['case_sensitive']).lower()}; "
        f"limit={config['limit']}; "
        f"available_only={str(config['available_only']).lower()}; "
        f"prompt={config['prompt_tone']}/{config['prompt_max_items']}"
    )


def build_comparison_rows(summary_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Build ranked Training/Test rows and return both phase winners."""
    training_summary = [row for row in summary_rows if row["phase"] == "TRAINING"]
    test_summary = [row for row in summary_rows if row["phase"] == "TEST"]
    best_training = max(
        training_summary,
        key=lambda row: (row["pass_rate"], row["mean_recall"], -row["mean_latency_ms"]),
    )
    best_test = max(
        test_summary,
        key=lambda row: (row["pass_rate"], row["mean_recall"], -row["mean_latency_ms"]),
    )
    training_ranked = sorted(
        training_summary,
        key=lambda row: (-row["pass_rate"], -row["mean_recall"], row["mean_latency_ms"]),
    )
    test_ranked = sorted(
        test_summary,
        key=lambda row: (-row["pass_rate"], -row["mean_recall"], row["mean_latency_ms"]),
    )
    training_ranks = {row["config_id"]: index for index, row in enumerate(training_ranked, start=1)}
    test_ranks = {row["config_id"]: index for index, row in enumerate(test_ranked, start=1)}
    rows: list[dict[str, Any]] = []
    for config in CONFIGS:
        train = next(row for row in training_summary if row["config_id"] == config["config_id"])
        test = next(row for row in test_summary if row["config_id"] == config["config_id"])
        recommendation_parts: list[str] = [CONFIG_NOTES.get(config["config_id"], "Parameter trade-off")]
        if config["config_id"] == best_training["config_id"]:
            recommendation_parts.append("selected from Training")
        if config["config_id"] == best_test["config_id"]:
            recommendation_parts.append("highest Test score")
        rows.append(
            {
                "config_id": config["config_id"],
                "config_name": config["name"],
                "parameters": config_parameters(config),
                "training_rank": training_ranks[config["config_id"]],
                "test_rank": test_ranks[config["config_id"]],
                "training_pass_rate": train["pass_rate"],
                "test_pass_rate": test["pass_rate"],
                "training_mean_recall": train["mean_recall"],
                "test_mean_recall": test["mean_recall"],
                "training_mean_latency_ms": train["mean_latency_ms"],
                "test_mean_latency_ms": test["mean_latency_ms"],
                "pass_rate_delta": round(test["pass_rate"] - train["pass_rate"], 4),
                "recall_delta": round(test["mean_recall"] - train["mean_recall"], 4),
                "latency_delta_ms": round(test["mean_latency_ms"] - train["mean_latency_ms"], 3),
                "selected_from_training": config["config_id"] == best_training["config_id"],
                "recommendation": "; ".join(recommendation_parts),
            }
        )
    return rows, best_training, best_test


def build_capability_comparison_rows(
    training_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    definitions = {
        "tool": {
            "capability": "Tool",
            "purpose": "Perform an action",
            "input": "Title, author, genre, year, and control parameters",
            "output": "Matching book records or a structured validation error",
        },
        "resource": {
            "capability": "Resource",
            "purpose": "Provide readable data",
            "input": "library://books/{book_id}",
            "output": "One structured book record or a not-found error",
        },
        "prompt": {
            "capability": "Prompt",
            "purpose": "Provide reusable instructions",
            "input": "Genre, author, year, tone, and item count",
            "output": "A generated librarian instruction",
        },
    }
    rows: list[dict[str, Any]] = []
    for kind, definition in definitions.items():
        train = [row for row in training_records if row["kind"] == kind]
        test = [row for row in test_records if row["kind"] == kind]
        rows.append(
            {
                **definition,
                "training_cases": len(train),
                "training_pass_rate": round(sum(row["score"] for row in train) / len(train), 4) if train else 0.0,
                "test_cases": len(test),
                "test_pass_rate": round(sum(row["score"] for row in test) / len(test), 4) if test else 0.0,
            }
        )
    return rows


def write_capability_comparison(path: Path, training_records: list[dict[str, Any]], test_records: list[dict[str, Any]]):
    rows = build_capability_comparison_rows(training_records, test_records)
    fields = [
        "capability",
        "purpose",
        "input",
        "output",
        "training_cases",
        "training_pass_rate",
        "test_cases",
        "test_pass_rate",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


SHOWCASE_CASE_IDS = ("TR-01", "TR-07", "TE-02", "TE-03", "TE-07", "TE-08", "TE-09")


def compact_text(value: Any, limit: int = 110) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def case_input_summary(case: dict[str, Any]) -> str:
    if case["kind"] == "tool":
        filters = [
            f"{key}={case[key]}"
            for key in ("title", "author", "genre", "published_year")
            if str(case.get(key, "")).strip()
        ]
        return ", ".join(filters) if filters else "no search filters"
    if case["kind"] == "resource":
        return f"library://books/{case['book_id']}"
    filters = [
        f"{key}={case[key]}"
        for key in ("genre", "author", "published_year")
        if str(case.get(key, "")).strip()
    ]
    filters.append(f"expected tone={case.get('tone', '')}")
    filters.append(f"expected max_items={case.get('max_items', '')}")
    return ", ".join(filters)


def expected_output_summary(case: dict[str, Any]) -> str:
    if case.get("expected_error"):
        return "structured error"
    if case["kind"] == "tool":
        return ", ".join(case.get("expected_ids", [])) or "empty result"
    if case["kind"] == "resource":
        return str(case.get("expected_id", ""))
    return f"{case.get('tone', '')} instruction, up to {case.get('max_items', '')}"


def actual_output_summary(record: dict[str, Any], case: dict[str, Any]) -> str:
    if record["error"]:
        return f"runtime error: {record['error']}"
    if case.get("expected_error"):
        return "structured error"
    if case["kind"] in {"tool", "resource"}:
        if record["returned_ids"]:
            return record["returned_ids"]
        return "empty result"
    return compact_text(record["output_excerpt"])


def scenario_interpretation(record: dict[str, Any], case: dict[str, Any], config: dict[str, Any]) -> str:
    if case.get("expected_error"):
        return "The invalid input is handled as a structured error without crashing the MCP session."
    if case["id"] == "TR-01" and config["match_mode"] == "exact":
        return "Exact matching does not treat the partial title as a complete title."
    if case["id"] == "TR-01" and config["available_only"]:
        return "available_only=True excludes BK007 because that record has no available copies."
    if case["id"] == "TR-01" and config["limit"] < len(case.get("expected_ids", [])):
        return f"limit={config['limit']} truncates the four expected records."
    if case["id"] == "TR-01":
        return "Contains matching retrieves all four Harry Potter records."
    if case["id"] == "TE-02":
        if config["match_mode"] == "exact":
            return "Exact matching treats 'the' as a complete title, so partial-title matches are excluded."
        return f"The common token is affected by limit={config['limit']}; a smaller limit lowers recall."
    if case["id"] == "TE-03" and config["case_sensitive"]:
        return "Case-sensitive matching can miss 'Dune' when the query is uppercase 'DUNE'."
    if case["id"] == "TE-03":
        return "Case-insensitive matching normalizes the uppercase query and finds Dune."
    if case["id"] in {"TE-09", "TE-10"}:
        if config["prompt_tone"] == case.get("tone") and config["prompt_max_items"] == case.get("max_items"):
            return "The Prompt parameters match the expected held-out instruction."
        return "The Prompt output differs because tone or max_items differs from the expected case."
    if record["status"] == "PASS":
        return "The output matches the expected behavior for this parameter set."
    return "The result differs from the expected case, showing a configuration trade-off."


def build_scenario_comparison_rows(
    training_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    cases: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    case_map = {case["id"]: case for case in cases}
    config_map = {config["config_id"]: config for config in CONFIGS}
    case_order = {case["id"]: index for index, case in enumerate(cases)}
    config_order = {config["config_id"]: index for index, config in enumerate(CONFIGS)}
    rows: list[dict[str, Any]] = []
    for record in [*training_records, *test_records]:
        case = case_map[record["case_id"]]
        config = config_map[record["config_id"]]
        rows.append(
            {
                "phase": record["phase"],
                "case_id": record["case_id"],
                "kind": record["kind"].title(),
                "scenario": case.get("description", ""),
                "input_parameters": case_input_summary(case),
                "configuration": record["config_id"],
                "config_name": record["config_name"],
                "status": record["status"],
                "expected_output": expected_output_summary(case),
                "actual_output": actual_output_summary(record, case),
                "recall": record["recall"],
                "latency_ms": record["latency_ms"],
                "interpretation": scenario_interpretation(record, case, config),
            }
        )
    rows.sort(key=lambda row: (case_order[row["case_id"]], config_order[row["configuration"]]))
    return rows


def write_scenario_comparison(path: Path, rows: list[dict[str, Any]]):
    fields = [
        "phase",
        "case_id",
        "kind",
        "scenario",
        "input_parameters",
        "configuration",
        "config_name",
        "status",
        "expected_output",
        "actual_output",
        "recall",
        "latency_ms",
        "interpretation",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        values = [compact_text(value).replace("|", "\\|") for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def html_table(headers: list[str], rows: list[list[Any]]) -> str:
    header_html = "".join(f"<th>{html_escape(str(header))}</th>" for header in headers)
    body_parts: list[str] = []
    for row in rows:
        cells: list[str] = []
        for value in row:
            text = compact_text(value)
            css_class = ""
            if text == "PASS":
                css_class = ' class="pass"'
            elif text == "FAIL":
                css_class = ' class="fail"'
            cells.append(f"<td{css_class}>{html_escape(text)}</td>")
        body_parts.append("<tr>" + "".join(cells) + "</tr>")
    return "<table><thead><tr>" + header_html + "</tr></thead><tbody>" + "".join(body_parts) + "</tbody></table>"


def write_presentation_report(
    markdown_path: Path,
    html_path: Path,
    summary: dict[str, Any],
    comparison_rows: list[dict[str, Any]],
    capability_rows: list[dict[str, Any]],
    scenario_rows: list[dict[str, Any]],
):
    """Write a readable report intended for live explanation and screenshots."""
    training_winner = next(row for row in comparison_rows if row["training_rank"] == 1)
    test_winner = next(row for row in comparison_rows if row["test_rank"] == 1)
    comparison_table_rows = [
        [
            f"{row['training_rank']} / {row['test_rank']}",
            row["config_id"],
            row["config_name"],
            row["parameters"],
            f"{row['training_pass_rate']:.1%}",
            f"{row['test_pass_rate']:.1%}",
            f"{row['pass_rate_delta']:+.1%}",
            f"{row['test_mean_recall']:.3f}",
            f"{row['test_mean_latency_ms']:.3f} ms",
            row["recommendation"],
        ]
        for row in comparison_rows
    ]
    capability_table_rows = [
        [
            row["capability"],
            row["purpose"],
            f"{row['training_pass_rate']:.1%}",
            f"{row['test_pass_rate']:.1%}",
            row["input"],
            row["output"],
        ]
        for row in capability_rows
    ]
    showcase_case_rows: dict[str, list[dict[str, Any]]] = {}
    for row in scenario_rows:
        if row["case_id"] in SHOWCASE_CASE_IDS:
            showcase_case_rows.setdefault(row["case_id"], []).append(row)

    markdown_parts = [
        "# MCP Python SDK Round 2 - Presentation Results",
        "",
        f"Generated (UTC): {summary['generated_utc']}",
        "",
        "## Executive result",
        "",
        f"- **Selected from Training:** Configuration {training_winner['config_id']} ({training_winner['config_name']}) with a {training_winner['training_pass_rate']:.1%} Training pass rate.",
        f"- **Best held-out Test result:** Configuration {test_winner['config_id']} ({test_winner['config_name']}) with an {test_winner['test_pass_rate']:.1%} Test pass rate.",
        f"- **Experiment size:** {summary['training_cases']} Training cases, {summary['test_cases']} Test cases, and {len(comparison_rows)} configurations.",
        "- The difference between the Training winner and the Test winner is a useful discussion about parameter trade-offs and generalization.",
        "",
        "## 1. Configuration comparison",
        "",
        markdown_table(
            ["Train/Test rank", "ID", "Configuration", "Parameters", "Training", "Test", "Test - Training", "Test recall", "Test latency", "Interpretation"],
            comparison_table_rows,
        ),
        "",
        "## 2. Capability comparison",
        "",
        markdown_table(
            ["Capability", "Role", "Training", "Test", "Input", "Output"],
            capability_table_rows,
        ),
        "",
        "## 3. Evidence from representative scenarios",
        "",
        "The following cases make the reason for each result visible instead of showing only aggregate latency and pass rates.",
        "",
    ]
    for case_id in SHOWCASE_CASE_IDS:
        rows = showcase_case_rows.get(case_id, [])
        if not rows:
            continue
        first = rows[0]
        markdown_parts.extend(
            [
                f"### {case_id} - {first['scenario']}",
                "",
                f"Input: `{first['input_parameters']}`",
                f"Expected: `{first['expected_output']}`",
                "",
                markdown_table(
                    ["Config", "Status", "Actual output", "Recall", "Latency", "Why it changed"],
                    [
                        [
                            row["configuration"],
                            row["status"],
                            row["actual_output"],
                            f"{row['recall']:.3f}",
                            f"{row['latency_ms']:.3f} ms",
                            row["interpretation"],
                        ]
                        for row in rows
                    ],
                ),
                "",
            ]
        )
    markdown_parts.extend(
        [
            "## 4. Main observations",
            "",
            f"1. Configuration {training_winner['config_id']} is the safest baseline because it is selected from known Training cases.",
            f"2. Configuration {test_winner['config_id']} performs best on the held-out Test set, showing that the Training winner is not automatically the universal winner.",
            "3. Exact matching improves strictness but can miss partial-title requests.",
            "4. A smaller result limit reduces response size but can reduce recall.",
            "5. Case-sensitive matching exposes the effect of uppercase versus lowercase input.",
            "6. Resource requests are stable because each URI targets one specific book record.",
            "7. Invalid Tool parameters and unknown Resource URIs are counted as expected structured behavior, not unexplained crashes.",
            "",
            "## 5. Files generated for presentation",
            "",
            "- `comparison_summary.csv`: ranked configuration comparison.",
            "- `capability_comparison.csv`: Tool, Resource, and Prompt comparison.",
            "- `scenario_comparison.csv`: case-level evidence for every configuration.",
            "- `presentation_report.md`: readable Markdown version of this report.",
            "- `presentation_report.html`: browser-ready version with formatted tables.",
        ]
    )
    markdown_path.write_text("\n".join(markdown_parts) + "\n", encoding="utf-8")

    html_sections = [
        "<!doctype html>",
        "<html lang=\"en\"><head><meta charset=\"utf-8\">",
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">",
        "<title>MCP Python SDK Round 2 - Presentation Results</title>",
        "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1500px;margin:32px auto;padding:0 24px;color:#172033;background:#f7f9fc}h1{color:#0b3b66}h2{margin-top:36px;color:#174f7c}h3{margin-top:28px;color:#28678f}.card{background:white;border:1px solid #dbe4ee;border-radius:12px;padding:20px;margin:18px 0;box-shadow:0 2px 8px #102a4312}.callout{border-left:5px solid #2d8a61;background:#edf9f2;padding:14px;margin:12px 0}table{border-collapse:collapse;width:100%;margin:12px 0 24px;background:white;font-size:14px}th{background:#0b3b66;color:white;text-align:left}th,td{border:1px solid #dbe4ee;padding:9px;vertical-align:top}tr:nth-child(even){background:#f4f8fb}.pass{color:#147a45;font-weight:700}.fail{color:#b02a37;font-weight:700}.muted{color:#5d6b7a;font-size:13px}.metric{display:inline-block;background:#eef5fb;border-radius:9px;padding:10px 14px;margin:4px 8px 4px 0}.metric strong{display:block;font-size:20px;color:#0b3b66}</style>",
        "</head><body>",
        "<h1>MCP Python SDK Round 2 - Presentation Results</h1>",
        f"<p class=\"muted\">Generated (UTC): {html_escape(str(summary['generated_utc']))}</p>",
        "<div class=\"card\"><h2>Executive result</h2>",
        f"<span class=\"metric\"><strong>{html_escape(training_winner['config_id'])}</strong>Training winner<br>{training_winner['training_pass_rate']:.1%} pass rate</span>",
        f"<span class=\"metric\"><strong>{html_escape(test_winner['config_id'])}</strong>Test winner<br>{test_winner['test_pass_rate']:.1%} pass rate</span>",
        f"<span class=\"metric\"><strong>{summary['training_cases']} + {summary['test_cases']}</strong>Training + Test cases</span>",
        "<div class=\"callout\">The Training winner and Test winner can differ. This is the central comparison to explain during the presentation.</div></div>",
        "<div class=\"card\"><h2>1. Configuration comparison</h2>",
        html_table(
            ["Train/Test rank", "ID", "Configuration", "Parameters", "Training", "Test", "Test - Training", "Test recall", "Test latency", "Interpretation"],
            comparison_table_rows,
        ),
        "</div>",
        "<div class=\"card\"><h2>2. Capability comparison</h2>",
        html_table(["Capability", "Role", "Training", "Test", "Input", "Output"], capability_table_rows),
        "</div>",
        "<div class=\"card\"><h2>3. Evidence from representative scenarios</h2>",
    ]
    for case_id in SHOWCASE_CASE_IDS:
        rows = showcase_case_rows.get(case_id, [])
        if not rows:
            continue
        first = rows[0]
        html_sections.extend(
            [
                f"<h3>{html_escape(case_id)} - {html_escape(first['scenario'])}</h3>",
                f"<p><strong>Input:</strong> {html_escape(first['input_parameters'])}<br><strong>Expected:</strong> {html_escape(first['expected_output'])}</p>",
                html_table(
                    ["Config", "Status", "Actual output", "Recall", "Latency", "Why it changed"],
                    [
                        [
                            row["configuration"],
                            row["status"],
                            row["actual_output"],
                            f"{row['recall']:.3f}",
                            f"{row['latency_ms']:.3f} ms",
                            row["interpretation"],
                        ]
                        for row in rows
                    ],
                ),
            ]
        )
    html_sections.extend(
        [
            "</div>",
            "<div class=\"card\"><h2>4. Main observations</h2><ol>",
            f"<li>Configuration {html_escape(training_winner['config_id'])} is selected from the known Training cases.</li>",
            f"<li>Configuration {html_escape(test_winner['config_id'])} has the strongest held-out Test result.</li>",
            "<li>Exact matching, result limits, availability filters, and case sensitivity create visible behavior trade-offs.</li>",
            "<li>Structured invalid-input responses demonstrate controlled failure handling.</li>",
            "</ol></div>",
            "</body></html>",
        ]
    )
    html_path.write_text("".join(html_sections), encoding="utf-8")


def write_log(path: Path, phase: str, records: list[dict[str, Any]], discovered: dict[str, list[str]]):
    lines = [
        f"MCP PYTHON SDK ROUND 2 - {phase} LOG",
        f"Generated (UTC): {datetime.now(timezone.utc).isoformat()}",
        "Transport: stdio",
        "Server: Campus Library Experiment Server",
        "",
    ]
    for config in CONFIGS:
        config_rows = [row for row in records if row["config_id"] == config["config_id"]]
        lines.append(f"CONFIG {config['config_id']} - {config['name']}")
        lines.append(
            "Parameters: "
            + json.dumps(
                {
                    key: config[key]
                    for key in (
                        "match_mode",
                        "case_sensitive",
                        "limit",
                        "available_only",
                        "prompt_tone",
                        "prompt_max_items",
                    )
                },
                sort_keys=True,
            )
        )
        lines.append(f"Discovered tools: {', '.join(discovered[config['config_id']])}")
        for row in config_rows:
            lines.append(
                f"[{row['status']}] {row['case_id']} ({row['kind']}) "
                f"score={row['score']} latency_ms={row['latency_ms']} "
                f"precision={row['precision']} recall={row['recall']}"
            )
            if row["error"]:
                lines.append(f"  error: {row['error']}")
            else:
                lines.append(f"  output: {row['output_excerpt']}")
        passed = sum(row["score"] for row in config_rows)
        lines.append(f"Config score: {passed}/{len(config_rows)}")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def run_all() -> dict[str, Any]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    training_cases = load_cases("training_cases.json")
    test_cases = load_cases("test_cases.json")

    training_records, training_discovered = await run_phase("TRAINING", training_cases)
    test_records, test_discovered = await run_phase("TEST", test_cases)
    write_csv(RESULT_DIR / "training_results.csv", training_records)
    write_csv(RESULT_DIR / "test_results.csv", test_records)
    write_log(LOG_DIR / "training_log.txt", "TRAINING", training_records, training_discovered)
    write_log(LOG_DIR / "test_log.txt", "TEST", test_records, test_discovered)

    summary_rows = aggregate(training_records, "TRAINING") + aggregate(test_records, "TEST")
    write_summary_csv(RESULT_DIR / "phase_summary.csv", summary_rows)

    comparison_rows, best_training, best_test = build_comparison_rows(summary_rows)
    write_comparison_csv(RESULT_DIR / "comparison_summary.csv", comparison_rows)
    capability_rows = build_capability_comparison_rows(training_records, test_records)
    write_capability_comparison(
        RESULT_DIR / "capability_comparison.csv",
        training_records,
        test_records,
    )
    scenario_rows = build_scenario_comparison_rows(
        training_records,
        test_records,
        [*training_cases, *test_cases],
    )
    write_scenario_comparison(RESULT_DIR / "scenario_comparison.csv", scenario_rows)
    summary = {
        "best_training_config": best_training["config_id"],
        "best_training_config_name": best_training["config_name"],
        "best_test_config": best_test["config_id"],
        "best_test_config_name": best_test["config_name"],
        "training_cases": len(training_cases),
        "test_cases": len(test_cases),
        "configurations": [config["config_id"] for config in CONFIGS],
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    (RESULT_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_presentation_report(
        RESULT_DIR / "presentation_report.md",
        RESULT_DIR / "presentation_report.html",
        summary,
        comparison_rows,
        capability_rows,
        scenario_rows,
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run_all()), indent=2))
