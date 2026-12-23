"""Stage 1 smoke test: Verify Inspect AI + Ollama + Qwen3 4B native tool calling."""

from __future__ import annotations

import json
import time
from typing import Any

from inspect_ai import Task, eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageAssistant, GenerateConfig, get_model
from inspect_ai.solver import generate, use_tools
from inspect_ai.tool import tool


@tool
def get_product_revenue():
    async def execute(product_name: str, month: str) -> str:
        """Retrieve total revenue for a product in a given month.

        Args:
            product_name: Product name in English (e.g., "Filter Coffee Powder").
            month: Month in YYYY-MM format (e.g., "2026-11").
        """
        mock_data = {
            ("Filter Coffee Powder", "2026-11"): 48500.0,
            ("Masala Tea Pack", "2026-11"): 31200.0,
        }
        rev = mock_data.get((product_name, month))
        if rev is None:
            return json.dumps({"error": f"No sales found for {product_name} in {month}"})
        return json.dumps({"product_name": product_name, "month": month, "revenue": rev})

    return execute


def build_smoke_task() -> Task:
    return Task(
        dataset=[
            Sample(
                id="smoke_en_01",
                input=(
                    "Use the get_product_revenue tool to find the revenue of "
                    "'Filter Coffee Powder' for '2026-11', then state the result."
                ),
            )
        ],
        solver=[
            use_tools(get_product_revenue()),
            generate(),
        ],
    )


def summarize_log(label: str, logs: list[Any], elapsed_s: float) -> dict[str, Any]:
    log = logs[0]
    sample = log.samples[0]
    assistant_msgs = [m for m in sample.messages if isinstance(m, ChatMessageAssistant)]

    tool_calls_observed: list[dict[str, Any]] = []
    reasoning_blocks: list[str] = []
    for msg in assistant_msgs:
        if getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                tool_calls_observed.append(
                    {
                        "function": tc.function,
                        "arguments": tc.arguments,
                        "type": getattr(tc, "type", None),
                    }
                )
        if isinstance(msg.content, list):
            for part in msg.content:
                if getattr(part, "type", None) == "reasoning":
                    reasoning_blocks.append(getattr(part, "reasoning", "") or "")
        elif isinstance(msg.content, str) and "<think>" in msg.content:
            reasoning_blocks.append(msg.content)

    final_text = sample.output.completion if sample.output else ""
    return {
        "label": label,
        "status": log.status,
        "elapsed_s": round(elapsed_s, 2),
        "tool_calls": tool_calls_observed,
        "has_reasoning": bool(reasoning_blocks),
        "reasoning_chars": sum(len(r) for r in reasoning_blocks),
        "final_completion_preview": final_text[:200],
    }


def run_single(label: str, config: GenerateConfig) -> dict[str, Any]:
    t0 = time.perf_counter()
    model = get_model(
        "ollama/qwen3:4b",
        config=config,
        emulate_tools=False,
    )
    logs = inspect_eval(
        build_smoke_task(),
        model=model,
        log_dir="logs/stage1_smoke",
        display="none",
    )
    elapsed = time.perf_counter() - t0
    return summarize_log(label, logs, elapsed)


def main() -> None:
    cfg_think_on = GenerateConfig(
        temperature=0.0,
        seed=42,
        max_tokens=1024,
    )
    cfg_think_off = GenerateConfig(
        temperature=0.0,
        seed=42,
        max_tokens=1024,
        extra_body={"think": False},
    )

    results = [
        run_single("thinking_on_run1", cfg_think_on),
        run_single("thinking_on_run2", cfg_think_on),
        run_single("thinking_off_run1", cfg_think_off),
    ]

    repeat_match = results[0]["tool_calls"] == results[1]["tool_calls"]
    output = {
        "results": results,
        "thinking_on_repeatability_exact_match": repeat_match,
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
