"""A scripted, offline stand-in for an LLM, as a Strands Model.

It plays the model's part inside the real Strands event loop (Agent, MCPClient,
MIND's MCP server): it streams the same tool-use events a model would, and
reads MIND's tool results to decide the next step. It never sees the expected
answer, so the reader can only pass by reading MIND.

Use it to test the Strands and MIND wiring without a model key or any model
cost.
"""

from __future__ import annotations

import json
import uuid
from typing import Any
from typing import Literal

from strands.models import Model

from . import rules

Role = Literal["writer", "reader", "cleaner"]


def result_text(content) -> str:
    """Flattens a Strands toolResult content list to text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            elif isinstance(block, dict) and "json" in block:
                parts.append(json.dumps(block["json"], ensure_ascii=False, default=str))
            else:
                parts.append(json.dumps(block, ensure_ascii=False, default=str))
        return "\n".join(parts)
    return json.dumps(content, ensure_ascii=False, default=str)


def turn_returns(messages: list[dict]) -> list[tuple[str, str]]:
    """(tool name, result text) for tool results since the last user prompt."""
    names: dict[str, str] = {}
    out: list[tuple[str, str]] = []
    for message in messages:
        blocks = message.get("content") or []
        if message.get("role") == "user" and any("text" in b for b in blocks):
            out = []
        for block in blocks:
            if "toolUse" in block:
                names[block["toolUse"]["toolUseId"]] = block["toolUse"]["name"]
            elif "toolResult" in block:
                res = block["toolResult"]
                out.append((names.get(res.get("toolUseId"), "?"), result_text(res.get("content"))))
    return out


def next_step(
    role: Role,
    done: list[tuple[str, str]],
    *,
    marker: str,
    color: str = "",
    item_id: str = "",
) -> tuple[str, Any]:
    """("tool", (name, input)) or ("text", reply)."""
    if role == "writer":
        if not done:
            return "tool", ("mind_remember", {
                "action": "create",
                "type": "entry",
                "title": rules.memory_title(marker),
                "content": rules.memory_content(marker, color),
                "tags": [rules.TAG],
                "source": "strands-agents",
            })
        return "text", "Saved to MIND."

    if role == "cleaner":
        if not done:
            return "tool", ("mind_remember", {"action": "delete", "item_id": item_id})
        return "text", "Deleted."

    # Reader: mind_query, then mind_remember search, then get.
    for _, text in done:
        found = rules.find_color_near_marker(text, marker)
        if found:
            return "text", f"The favorite color for marker {marker} is {found}."
    if not done:
        return "tool", ("mind_query", {
            "query": f"favorite color for marker {marker}", "retrieve_only": True,
        })
    if len(done) == 1:
        return "tool", ("mind_remember", {"action": "search", "query": marker, "limit": 5})
    if len(done) == 2:
        item = rules.id_for_marker(done[-1][1], marker)
        if item:
            return "tool", ("mind_remember", {"action": "get", "item_id": item})
    return "text", f"MIND has no memory for marker {marker}."


def stream_events(kind: str, payload: Any) -> list[dict]:
    """The Bedrock ConverseStream-shaped events Strands expects from a model."""
    events: list[dict] = [{"messageStart": {"role": "assistant"}}]
    if kind == "tool":
        name, tool_input = payload
        events += [
            {"contentBlockStart": {"start": {"toolUse": {
                "toolUseId": f"tooluse_{uuid.uuid4().hex[:12]}", "name": name}}}},
            {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(tool_input)}}}},
            {"contentBlockStop": {}},
            {"messageStop": {"stopReason": "tool_use"}},
        ]
    else:
        events += [
            {"contentBlockDelta": {"delta": {"text": payload}}},
            {"contentBlockStop": {}},
            {"messageStop": {"stopReason": "end_turn"}},
        ]
    return events


class ScriptedModel(Model):
    """A Strands Model that follows the writer, reader or cleaner script."""

    def __init__(self, role: Role, *, marker: str, color: str = "", item_id: str = ""):
        self.role = role
        self.config = {"model_id": f"scripted-{role}", "marker": marker,
                       "color": color, "item_id": item_id}

    def update_config(self, **model_config: Any) -> None:
        self.config.update(model_config)

    def get_config(self) -> dict:
        return dict(self.config)

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        raise NotImplementedError("The scripted model does not do structured output.")
        yield  # pragma: no cover

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        kind, payload = next_step(
            self.role,
            turn_returns(messages),
            marker=self.config["marker"],
            color=self.config["color"],
            item_id=self.config["item_id"],
        )
        for event in stream_events(kind, payload):
            yield event


def scripted_model(role: Role, *, marker: str, color: str = "", item_id: str = "") -> ScriptedModel:
    return ScriptedModel(role, marker=marker, color=color, item_id=item_id)
