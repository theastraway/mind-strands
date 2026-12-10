"""Live check: a Strands agent remembers a fact in MIND, a fresh agent recalls it.

    python -m mind_check.check                                  # scripted model, no cost
    MIND_STRANDS_MODEL=us.anthropic.claude-sonnet-5-5-v1:0 python -m mind_check.check

Env:
  MIND_API_KEY         required. Never printed.
  MIND_STRANDS_MODEL   "scripted" (default) or a Bedrock model id.
  READ_ATTEMPTS        reader attempts (default 3), READ_WAIT_SECONDS between
                       them (default 10).
  KEEP_TEST_MEMORY=1   keep the test entry. By default the check deletes it.
  TRANSCRIPT           path to write a JSON transcript (no secrets, no private
                       MIND results: only tool names, args and result sizes).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time

from mind_agent.agent import build_agent
from mind_agent.agent import mind_api_key
from mind_agent.agent import mind_client

from . import rules
from .scripted import result_text
from .scripted import scripted_model


def summarize(messages: list[dict], marker: str) -> tuple[list[dict], list[dict]]:
    """Tool calls and results from a Strands message list."""
    calls, results, names = [], [], {}
    for message in messages:
        for block in message.get("content") or []:
            if "toolUse" in block:
                use = block["toolUse"]
                names[use["toolUseId"]] = use["name"]
                calls.append({"tool": use["name"], "args": use.get("input") or {}})
            elif "toolResult" in block:
                res = block["toolResult"]
                text = result_text(res.get("content"))
                results.append({
                    "tool": names.get(res.get("toolUseId"), "?"),
                    "chars": len(text),
                    "has_marker": marker.lower() in text.lower(),
                    "is_error": res.get("status") == "error"
                    or text.lstrip().startswith('{"error"'),
                    "_text": text,  # kept in memory only, never written out
                })
    return calls, results


def run_agent(agent, prompt: str, marker: str) -> dict:
    """One fresh agent (no message history), one prompt."""
    result = agent(prompt)
    calls, results = summarize(agent.messages, marker)
    return {"calls": calls, "results": results, "final": str(result).strip()}


def public(step: dict) -> dict:
    return {
        "calls": step["calls"],
        "results": [{k: v for k, v in r.items() if k != "_text"} for r in step["results"]],
        "final": step["final"],
    }


def main() -> int:
    mind_api_key()  # fail fast if unset
    model_name = os.environ.get("MIND_STRANDS_MODEL", "scripted")
    scripted = model_name == "scripted"
    attempts = int(os.environ.get("READ_ATTEMPTS", "3"))
    wait = float(os.environ.get("READ_WAIT_SECONDS", "10"))
    marker = os.environ.get("MIND_MARKER") or rules.new_marker()
    color = os.environ.get("MIND_COLOR") or rules.pick_color()
    title = rules.memory_title(marker)
    transcript = {
        "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "model": model_name,
        "marker": marker,
        "expected_color": color,
        "steps": [],
    }

    def model_for(role: str, **kw):
        return scripted_model(role, marker=marker, **kw) if scripted else model_name

    # One MCP connection to MIND, shared by every agent below. Each agent is
    # new, with an empty message history, so nothing passes between them
    # except what MIND stores.
    with mind_client() as client:
        listed = [t.tool_name for t in client.list_tools_sync()]
        print(f"MIND MCP tools offered: {', '.join(sorted(listed))}")

        # 1. Writer saves the fact.
        writer = build_agent(model_for("writer", color=color), name="writer",
                             client=client, callback_handler=None)
        w = run_agent(
            writer,
            f"Remember this in MIND as a private entry titled {title!r}:"
            f" {rules.memory_content(marker, color)}",
            marker,
        )
        transcript["steps"].append({"agent": "writer", **public(w)})
        created = [r for r in w["results"] if r["tool"] == "mind_remember" and not r["is_error"]]
        if not created:
            print("FAIL: writer did not save to MIND")
            return finish(transcript, False, "writer did not save")
        ids = rules.extract_ids(created[-1]["_text"])
        item_id = ids[0] if ids else ""
        print(f"writer saved {title!r} (id {item_id[:8] + '-...' if item_id else 'unknown'})")

        # 2. A fresh reader recalls it.
        ok, reason = False, "not run"
        for attempt in range(1, attempts + 1):
            reader = build_agent(model_for("reader"), name="reader",
                                 client=client, callback_handler=None)
            r = run_agent(
                reader,
                f"What is the favorite color for marker {marker}? Look it up in MIND."
                " Answer with the color.",
                marker,
            )
            transcript["steps"].append({"agent": f"reader attempt {attempt}", **public(r)})
            for c, res in zip(r["calls"], r["results"]):
                label = c["tool"] + (f" {c['args'].get('action')}" if "action" in c["args"] else "")
                print(f"  reader: {label:<22} -> {res['chars']:,} chars,"
                      f" marker {'found' if res['has_marker'] else 'not found'}")
            ok, reason = rules.evaluate(color, r["final"], [c["tool"] for c in r["calls"]])
            print(f"reader attempt {attempt}: {r['final']!r} -> {reason}")
            if ok or attempt == attempts:
                break
            time.sleep(wait)

        # 3. Clean up with a direct tool call: agent.tool.<name>(...), no model.
        if item_id and os.environ.get("KEEP_TEST_MEMORY") != "1":
            cleaner = build_agent(scripted_model("cleaner", marker=marker), name="cleaner",
                                  client=client, callback_handler=None,
                                  record_direct_tool_call=False)
            out = cleaner.tool.mind_remember(action="delete", item_id=item_id)
            text = result_text(out.get("content"))
            failed = out.get("status") == "error" or text.lstrip().startswith('{"error"')
            transcript["steps"].append({"agent": "cleaner (direct tool call)", "calls": [
                {"tool": "mind_remember", "args": {"action": "delete", "item_id": item_id}}],
                "results": [{"tool": "mind_remember", "chars": len(text), "is_error": failed}]})
            print("cleanup:", "FAILED" if failed else "deleted")

    print("PASS" if ok else "FAIL", "-", reason)
    return finish(transcript, ok, reason)


def finish(transcript: dict, ok: bool, reason: str = "") -> int:
    transcript["pass"] = ok
    transcript["reason"] = reason
    path = os.environ.get("TRANSCRIPT")
    if path:
        with open(path, "w") as f:
            json.dump(transcript, f, indent=2)
            f.write("\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
