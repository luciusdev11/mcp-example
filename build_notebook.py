"""Create the executable Round 2 experiment notebook."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "notebooks" / "mcp_round2_experiment.ipynb"


def markdown(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


cells = [
    markdown(
        """# MCP Python SDK - Round 2 Experiment Lab

This notebook evaluates a configurable Campus Library MCP Server through a real local stdio connection.

The experiment keeps the transport fixed and changes Tool, Resource, and Prompt parameters. The TRAINING phase compares known scenarios; the TEST phase evaluates held-out scenarios. These labels describe experiment calibration and evaluation, not Machine Learning model training.
"""
    ),
    code(
        """# Cell 1 - Verify the notebook environment
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

cwd = Path.cwd().resolve()
PROJECT_DIR = next(
    (
        candidate
        for candidate in (cwd, *cwd.parents)
        if (candidate / 'stdio_server.py').exists()
        and (candidate / 'data' / 'training_cases.json').exists()
    ),
    cwd,
)
sys.path.insert(0, str(PROJECT_DIR))

assert (PROJECT_DIR / 'stdio_server.py').exists(), 'Open this notebook from the round2/notebooks folder.'
print('Project folder:', PROJECT_DIR)
print('MCP Python SDK version:', version('mcp'))
print('Notebook Python:', sys.executable)
"""
    ),
    markdown(
        """## 1. Load the dataset, cases, and configuration matrix

Each configuration changes a visible MCP input parameter. This makes the result difference easy to explain and reproduce.
"""
    ),
    code(
        """# Cell 2 - Load data and configuration definitions
from experiment_runner import CONFIGS, load_cases

catalog = json.loads((PROJECT_DIR / 'data' / 'books.json').read_text(encoding='utf-8'))
training_cases = load_cases('training_cases.json')
test_cases = load_cases('test_cases.json')

print('Catalog records:', len(catalog))
print('Training cases:', len(training_cases))
print('Test cases:', len(test_cases))
print('\\nCONFIGURATIONS')
for config in CONFIGS:
    print(config['config_id'], config['name'], {
        'match_mode': config['match_mode'],
        'case_sensitive': config['case_sensitive'],
        'limit': config['limit'],
        'available_only': config['available_only'],
        'prompt_tone': config['prompt_tone'],
        'prompt_max_items': config['prompt_max_items'],
    })
"""
    ),
    markdown(
        """## 2. Prove the MCP connection and inspect capability discovery

This cell starts the Server as a child process, performs the MCP connection negotiation, and asks the Server what it exposes.
"""
    ),
    code(
        """# Cell 3 - Connect through stdio and discover capabilities
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_ERROR_LOG = sys.__stderr__ if sys.__stderr__ is not None else sys.stderr
server_params = StdioServerParameters(
    command=sys.executable,
    args=['stdio_server.py'],
    cwd=str(PROJECT_DIR),
    env=dict(os.environ),
)

async with Client(stdio_client(server_params, errlog=SERVER_ERROR_LOG)) as client:
    print('Connected to:', client.server_info.name if client.server_info else 'Unknown')
    print('Protocol:', client.protocol_version)
    tools = await client.list_tools()
    resources = await client.list_resource_templates()
    prompts = await client.list_prompts()
    print('Tools:', [item.name for item in tools.tools])
    print('Resource templates:', [item.uri_template for item in resources.resource_templates])
    print('Prompts:', [item.name for item in prompts.prompts])
"""
    ),
    markdown(
        """## 3. Compare the three MCP capability types

The same MCP connection can expose a Tool, a Resource, and a Prompt. Their outputs differ because their roles differ: action, data access, and reusable instruction.
"""
    ),
    code(
        """# Cell 4 - Run one Tool, one Resource, and one Prompt scenario
from experiment_runner import extract_tool_payload

async with Client(stdio_client(server_params, errlog=SERVER_ERROR_LOG)) as client:
    tool_result = await client.call_tool(
        'search_books',
        {
            'title': 'Harry Potter',
            'match_mode': 'contains',
            'case_sensitive': False,
            'limit': 5,
            'available_only': False,
        },
    )
    resource_result = await client.read_resource('library://books/BK004')
    prompt_result = await client.get_prompt(
        'recommend_books',
        arguments={
            'genre': 'Mystery',
            'author': 'Agatha Christie',
            'published_year': '',
            'max_items': '3',
            'tone': 'concise',
        },
    )

tool_payload = extract_tool_payload(tool_result)
resource_payload = json.loads(resource_result.contents[0].text)
prompt_text = '\\n'.join(message.content.text for message in prompt_result.messages)
print('TOOL OUTPUT:', [book['id'] for book in tool_payload['books']])
print('RESOURCE OUTPUT:', resource_payload['id'], resource_payload['title'])
print('PROMPT OUTPUT:', prompt_text)
"""
    ),
    code(
        """# Cell 5 - Observe structured invalid-input handling
async with Client(stdio_client(server_params, errlog=SERVER_ERROR_LOG)) as client:
    invalid_result = await client.call_tool(
        'search_books',
        {
            'title': '',
            'author': '',
            'genre': '',
            'published_year': 'twenty twenty',
            'match_mode': 'contains',
            'case_sensitive': False,
            'limit': 5,
            'available_only': False,
        },
    )
print('INVALID INPUT OUTPUT:', extract_tool_payload(invalid_result))
"""
    ),
    markdown(
        """## 4. Run the TRAINING phase

The Client calls every capability through MCP. It never imports and calls a Server handler directly.
"""
    ),
    code(
        """# Cell 6 - Execute all configurations on known training cases
from experiment_runner import aggregate, run_phase

training_records, training_discovered = await run_phase('TRAINING', training_cases)
training_summary = aggregate(training_records, 'TRAINING')

for row in training_summary:
    print(
        f"Config {row['config_id']} ({row['config_name']}): "
        f"pass_rate={row['pass_rate']:.0%}, "
        f"recall={row['mean_recall']:.3f}, "
        f"latency={row['mean_latency_ms']:.3f} ms"
    )
"""
    ),
    code(
        """# Cell 7 - Inspect one result from every configuration
for config_id in [config['config_id'] for config in CONFIGS]:
    rows = [row for row in training_records if row['config_id'] == config_id]
    print(f"\\nCONFIG {config_id}")
    for row in rows:
        print(
            row['case_id'], row['kind'], row['status'],
            'returned=', row['returned_ids'],
            'recall=', row['recall']
        )
"""
    ),
    code(
        """# Cell 8 - Select the best configuration from TRAINING
best_training = max(
    training_summary,
    key=lambda row: (row['pass_rate'], row['mean_recall'], -row['mean_latency_ms'])
)
print('Selected configuration:', best_training['config_id'], best_training['config_name'])
print('Selection rule: highest pass rate, then recall, then lower latency.')
"""
    ),
    markdown(
        """## 5. Run the TEST phase

The test cases were not used to select the configuration. They include a common token, uppercase input, an unknown Resource URI, and a different Prompt request.
"""
    ),
    code(
        """# Cell 9 - Execute all configurations on held-out test cases
test_records, test_discovered = await run_phase('TEST', test_cases)
test_summary = aggregate(test_records, 'TEST')

for row in test_summary:
    marker = '  <-- selected in training' if row['config_id'] == best_training['config_id'] else ''
    print(
        f"Config {row['config_id']} ({row['config_name']}): "
        f"pass_rate={row['pass_rate']:.0%}, "
        f"recall={row['mean_recall']:.3f}, "
        f"latency={row['mean_latency_ms']:.3f} ms{marker}"
    )
"""
    ),
    code(
        """# Cell 10 - Compare selected and alternative configurations
for config in CONFIGS:
    train = next(row for row in training_summary if row['config_id'] == config['config_id'])
    test = next(row for row in test_summary if row['config_id'] == config['config_id'])
    print(
        f"{config['config_id']} {config['name']}: "
        f"training={train['pass_rate']:.0%}, "
        f"test={test['pass_rate']:.0%}, "
        f"test_recall={test['mean_recall']:.3f}"
    )
"""
    ),
    markdown(
        """## 6. Presentation-ready result comparison

These cells turn the raw records into readable tables. They are the best cells to show during the presentation because they explain both the score and the reason for the score.
"""
    ),
    code(
        """# Cell 11 - Display the ranked configuration comparison
from IPython.display import Markdown, display
from experiment_runner import build_comparison_rows, markdown_table

summary_rows = training_summary + test_summary
comparison_rows, training_winner, test_winner = build_comparison_rows(summary_rows)
comparison_table_rows = [
    [
        f\"{row['training_rank']} / {row['test_rank']}\",
        row['config_id'],
        row['config_name'],
        row['parameters'],
        f\"{row['training_pass_rate']:.1%}\",
        f\"{row['test_pass_rate']:.1%}\",
        f\"{row['pass_rate_delta']:+.1%}\",
        f\"{row['test_mean_recall']:.3f}\",
        f\"{row['test_mean_latency_ms']:.3f} ms\",
        row['recommendation'],
    ]
    for row in comparison_rows
]
display(Markdown(\"## Ranked configuration comparison\\n\\n\" + markdown_table(
    ['Train/Test rank', 'ID', 'Configuration', 'Parameters', 'Training', 'Test', 'Test - Training', 'Test recall', 'Test latency', 'Interpretation'],
    comparison_table_rows,
)))
print('Training winner:', training_winner['config_id'], training_winner['config_name'])
print('Test winner:', test_winner['config_id'], test_winner['config_name'])
"""
    ),
    code(
        """# Cell 12 - Compare Tool, Resource, and Prompt results
from experiment_runner import build_capability_comparison_rows

capability_rows = build_capability_comparison_rows(training_records, test_records)
capability_table_rows = [
    [
        row['capability'],
        row['purpose'],
        f\"{row['training_pass_rate']:.1%}\",
        f\"{row['test_pass_rate']:.1%}\",
        row['input'],
        row['output'],
    ]
    for row in capability_rows
]
display(Markdown(\"## Capability comparison\\n\\n\" + markdown_table(
    ['Capability', 'Role', 'Training', 'Test', 'Input', 'Output'],
    capability_table_rows,
)))
"""
    ),
    code(
        """# Cell 13 - Show case-level evidence for the most explainable scenarios
from experiment_runner import SHOWCASE_CASE_IDS, build_scenario_comparison_rows

scenario_rows = build_scenario_comparison_rows(
    training_records,
    test_records,
    [*training_cases, *test_cases],
)
for case_id in SHOWCASE_CASE_IDS:
    selected = [row for row in scenario_rows if row['case_id'] == case_id]
    if not selected:
        continue
    first = selected[0]
    evidence_rows = [
        [
            row['configuration'],
            row['status'],
            row['actual_output'],
            f\"{row['recall']:.3f}\",
            f\"{row['latency_ms']:.3f} ms\",
            row['interpretation'],
        ]
        for row in selected
    ]
    display(Markdown(
        f\"### {case_id} - {first['scenario']}\\n\\n\"
        f\"Input: `{first['input_parameters']}`\\n\\n\"
        f\"Expected: `{first['expected_output']}`\\n\\n\"
        + markdown_table(
            ['Config', 'Status', 'Actual output', 'Recall', 'Latency', 'Why it changed'],
            evidence_rows,
        )
    ))
"""
    ),
    markdown(
        """## 7. Detailed scenario and request evidence

These cells provide additional information for speaking and comparison. They show selected configurations case by case and then expose real MCP request-response traces.
"""
    ),
    code(
        """# Cell 14 - Compare the Training winner and Test winner case by case
selected_ids = {training_winner['config_id'], test_winner['config_id']}
detailed_rows = [
    row for row in scenario_rows
    if row['configuration'] in selected_ids
]
display(Markdown(
    \"## Selected-configuration scenario evidence\\n\\n\" + markdown_table(
        ['Phase', 'Case', 'Kind', 'Input', 'Expected', 'Config', 'Status', 'Actual output', 'Recall', 'Latency', 'Explanation'],
        [
            [
                row['phase'],
                row['case_id'],
                row['kind'],
                row['input_parameters'],
                row['expected_output'],
                row['configuration'],
                row['status'],
                row['actual_output'],
                f\"{row['recall']:.3f}\",
                f\"{row['latency_ms']:.3f} ms\",
                row['interpretation'],
            ]
            for row in detailed_rows
        ],
    )
))
"""
    ),
    code(
        """# Cell 15 - Compare Configuration A and E on the same TEST cases
test_case_ids = [case['id'] for case in test_cases]
selected_test_rows = {
    (row['case_id'], row['configuration']): row
    for row in scenario_rows
    if row['phase'] == 'TEST'
}
side_by_side_rows = []
for case_id in test_case_ids:
    baseline = selected_test_rows[(case_id, 'A')]
    alternative = selected_test_rows[(case_id, 'E')]
    side_by_side_rows.append([
        case_id,
        baseline['expected_output'],
        f\"{baseline['status']}: {baseline['actual_output']}\",
        f\"{baseline['recall']:.3f}\",
        f\"{alternative['status']}: {alternative['actual_output']}\",
        f\"{alternative['recall']:.3f}\",
        alternative['interpretation'],
    ])
display(Markdown(
    \"## Configuration A vs E on held-out TEST cases\\n\\n\" + markdown_table(
        ['Case', 'Expected', 'A output', 'A recall', 'E output', 'E recall', 'Interpretation'],
        side_by_side_rows,
    )
))
"""
    ),
    code(
        """# Cell 16 - Trace a real MCP Tool request and response
tool_trace_request = {
    'title': 'Harry Potter',
    'author': '',
    'genre': '',
    'published_year': '',
    'match_mode': 'contains',
    'case_sensitive': False,
    'limit': 5,
    'available_only': False,
}
async with Client(stdio_client(server_params, errlog=SERVER_ERROR_LOG)) as client:
    tool_trace_result = await client.call_tool('search_books', tool_trace_request)
tool_trace_payload = extract_tool_payload(tool_trace_result)
display(Markdown(
    \"## MCP Tool request-response trace\\n\\n\"
    + \"**Method:** `tools/call`\\n\\n\"
    + \"**Tool:** `search_books`\\n\\n\"
    + \"**Request parameters:**\\n\\n```json\\n\"
    + json.dumps(tool_trace_request, indent=2)
    + \"\\n```\\n\\n**Structured response:**\\n\\n```json\\n\"
    + json.dumps(tool_trace_payload, indent=2)
    + \"\\n```\"
))
"""
    ),
    code(
        """# Cell 17 - Trace Resource, Prompt, and structured error outputs
invalid_request = {
    'title': '',
    'author': '',
    'genre': '',
    'published_year': 'twenty twenty',
    'match_mode': 'contains',
    'case_sensitive': False,
    'limit': 5,
    'available_only': False,
}
async with Client(stdio_client(server_params, errlog=SERVER_ERROR_LOG)) as client:
    invalid_trace_result = await client.call_tool('search_books', invalid_request)
    resource_trace_result = await client.read_resource('library://books/BK004')
    prompt_trace_result = await client.get_prompt(
        'recommend_books',
        arguments={
            'genre': 'Mystery',
            'author': 'Agatha Christie',
            'published_year': '',
            'max_items': '3',
            'tone': 'concise',
        },
    )
invalid_trace_payload = extract_tool_payload(invalid_trace_result)
resource_trace_payload = json.loads(resource_trace_result.contents[0].text)
prompt_trace_text = '\\n'.join(message.content.text for message in prompt_trace_result.messages)
display(Markdown(
    \"## Other MCP outputs\\n\\n\"
    + \"**Invalid Tool input:**\\n\\n```json\\n\"
    + json.dumps(invalid_trace_payload, indent=2)
    + \"\\n```\\n\\n**Resource output (`library://books/BK004`):**\\n\\n```json\\n\"
    + json.dumps(resource_trace_payload, indent=2)
    + \"\\n```\\n\\n**Prompt output:**\\n\\n```text\\n\"
    + prompt_trace_text
    + \"\\n```\"
))
"""
    ),
    markdown(
        """## 8. Materialize the official CSV, TXT, Markdown, and HTML artifacts

The final cell reruns the complete experiment once and writes canonical outputs to logs and results. The HTML report can be opened in a browser and captured for presentation.
"""
    ),
    code(
        """# Cell 18 - Write canonical logs and presentation reports
from experiment_runner import run_all

final_summary = await run_all()
print(json.dumps(final_summary, indent=2))
print('Training log:', PROJECT_DIR / 'logs' / 'training_log.txt')
print('Test log:', PROJECT_DIR / 'logs' / 'test_log.txt')
print('Comparison CSV:', PROJECT_DIR / 'results' / 'comparison_summary.csv')
print('Capability CSV:', PROJECT_DIR / 'results' / 'capability_comparison.csv')
print('Scenario CSV:', PROJECT_DIR / 'results' / 'scenario_comparison.csv')
print('Presentation Markdown:', PROJECT_DIR / 'results' / 'presentation_report.md')
print('Presentation HTML:', PROJECT_DIR / 'results' / 'presentation_report.html')
"""
    ),
    markdown(
        """## 9. Interpretation guide

- Configuration A is the balanced baseline for partial-title retrieval.
- Configuration B is useful for strict exact-title lookup but is expected to miss partial queries.
- Configuration C protects the user from unavailable books but can reduce recall.
- Configuration D demonstrates the trade-off between a small response and lower recall.
- Configuration E demonstrates why case normalization matters and changes the Prompt style at the same time.

The main conclusion should compare behavior, accuracy, latency, and failure modes rather than claiming that the MCP SDK itself is a trained model.
"""
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python (MCP Round 2 Experiment)",
            "language": "python",
            "name": "mcp-round2-experiment",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(OUT)
