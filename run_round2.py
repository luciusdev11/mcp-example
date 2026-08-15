"""Run the complete Round 2 MCP experiment."""

from __future__ import annotations

import asyncio
import json

from experiment_runner import run_all


if __name__ == "__main__":
    summary = asyncio.run(run_all())
    print("ROUND 2 EXPERIMENT COMPLETE")
    print(json.dumps(summary, indent=2))
