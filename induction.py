"""Render the bilingual experiment prompts and extract a graph with a supplied backend."""

import json
from pathlib import Path
from functools import lru_cache


@lru_cache(None)
def _template(name):
    return (Path(__file__).parent / "prompts" / name).read_text("utf-8").strip()


def messages(text, language, arm="protocol"):
    """Use zh or la. The selected test configuration uses protocol, base and cot."""
    if language not in ("zh", "la") or arm not in (
        "protocol",
        "general_protocol",
        "base",
        "cot",
    ):
        raise ValueError("Unknown language or prompt")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a passage")
    system = _template(
        {
            "protocol": "system_protocol.txt",
            "general_protocol": "general_system_protocol.txt",
            "base": "system_base.txt",
            "cot": "system_cot.txt",
        }[arm]
    )
    if "{PROTOCOL}" in system:
        system = system.replace(
            "{PROTOCOL}",
            _template("Protocol_ZH.md" if language == "zh" else "Protocol_EN.md"),
        )
    task = _template("task.txt" if arm == "protocol" else "general_task.txt")
    return [
        dict(role="system", content=system),
        dict(role="user", content=task.format(language=language, target_text=text)),
    ]


def induce(text, language, complete, arm="protocol"):
    """complete(messages) must return a JSON string or decoded object. No automatic retries."""
    graph = complete(messages(text, language, arm))
    if isinstance(graph, str):
        graph = json.loads(graph)
    if not isinstance(graph, dict) or not all(
        isinstance(graph.get(k), list) and all(isinstance(e, dict) for e in graph[k])
        for k in ("entities", "relations")
    ):
        raise ValueError("Expected a graph with two arrays of objects")
    return graph
