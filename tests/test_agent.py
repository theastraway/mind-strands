"""Agent wiring tests. No network, no key, no model cost."""

import json

import pytest
from strands import Agent
from strands import tool
from strands.tools.mcp import MCPClient

from mind_agent import agent as mod
from mind_check import check
from mind_check import scripted


def test_module_loads_without_key(monkeypatch):
    monkeypatch.delenv("MIND_API_KEY", raising=False)
    assert mod.MEMORY_TOOLS == ("mind_context", "mind_query", "mind_remember")
    with pytest.raises(RuntimeError, match="MIND_API_KEY"):
        mod.mind_client()


def test_client_reads_key_url_and_filter(monkeypatch):
    monkeypatch.setenv("MIND_API_KEY", "mind_test_123")
    monkeypatch.setenv("MIND_MCP_URL", "https://example.test/mcp")
    seen = {}
    real_init = MCPClient.__init__

    def spy(self, *a, **kw):
        seen.update(kw)
        real_init(self, *a, **kw)

    monkeypatch.setattr(MCPClient, "__init__", spy)
    assert isinstance(mod.mind_client(), MCPClient)
    assert seen["url"] == "https://example.test/mcp"
    assert seen["headers"] == {"Authorization": "Bearer mind_test_123"}
    assert seen["tool_filters"] == {"allowed": list(mod.MEMORY_TOOLS)}
    mod.mind_client(tools=None)
    assert seen["tool_filters"] is None


def _messages(*returns):
    msgs = [{"role": "user", "content": [{"text": "question"}]}]
    for i, (name, payload) in enumerate(returns):
        tid = f"t{i}"
        msgs.append({"role": "assistant", "content": [
            {"toolUse": {"toolUseId": tid, "name": name, "input": {}}}]})
        msgs.append({"role": "user", "content": [{"toolResult": {
            "toolUseId": tid, "status": "success",
            "content": [{"text": json.dumps(payload)}]}}]})
    return msgs


def _step(role, msgs, **kw):
    return scripted.next_step(role, scripted.turn_returns(msgs), marker="strands-9", **kw)


def test_scripted_reader_falls_back_to_search_then_get():
    kind, (name, _) = _step("reader", _messages())
    assert (kind, name) == ("tool", "mind_query")

    kind, (name, args) = _step("reader", _messages(("mind_query", {"text": "nothing new"})))
    assert (name, args["action"]) == ("mind_remember", "search")

    hit = {"entries": [{"entry_id": "53a52355-9f69-4273-aa20-e4feeba2d49f",
                        "title": "Strands MIND check strands-9"}]}
    _, (name, args) = _step("reader", _messages(("mind_query", {}), ("mind_remember", hit)))
    assert args == {"action": "get", "item_id": "53a52355-9f69-4273-aa20-e4feeba2d49f"}

    got = {"content": "Marker strands-9. The favorite color for marker strands-9 is ochre."}
    kind, text = _step("reader", _messages(("mind_query", {}), ("mind_remember", hit),
                                           ("mind_remember", got)))
    assert kind == "text" and "ochre" in text


def test_scripted_reader_says_not_found():
    kind, text = _step("reader", _messages(("mind_query", {}), ("mind_remember", {"entries": []})))
    assert kind == "text" and "no memory" in text


def test_turn_returns_resets_on_new_user_prompt():
    msgs = _messages(("mind_query", "old"))
    msgs.append({"role": "user", "content": [{"text": "next"}]})
    assert scripted.turn_returns(msgs) == []


def test_scripted_writer_and_cleaner():
    _, (_, args) = _step("writer", _messages(), color="teal")
    assert args["type"] == "entry" and "teal" in args["content"]
    _, (_, args) = _step("cleaner", _messages(), item_id="abc")
    assert args == {"action": "delete", "item_id": "abc"}


def test_stream_events_shape():
    events = scripted.stream_events("tool", ("mind_query", {"query": "x"}))
    assert events[-1] == {"messageStop": {"stopReason": "tool_use"}}
    start = events[1]["contentBlockStart"]["start"]["toolUse"]
    assert start["name"] == "mind_query"
    assert json.loads(events[2]["contentBlockDelta"]["delta"]["toolUse"]["input"]) == {"query": "x"}
    assert scripted.stream_events("text", "hi")[-1]["messageStop"]["stopReason"] == "end_turn"


def test_full_loop_with_offline_tools():
    """The real Strands event loop with the scripted model and local stand-ins for MIND."""
    store = {}
    eid = "53a52355-9f69-4273-aa20-e4feeba2d49f"

    @tool
    def mind_remember(action: str, item_id: str = "", content: str = "", query: str = "",
                      title: str = "", type: str = "", tags: list[str] | None = None,
                      source: str = "", limit: int = 5) -> dict:
        """Stand-in for MIND's mind_remember."""
        if action == "create":
            store[eid] = content
            return {"entry_id": eid}
        if action == "search":
            return {"entries": [{"entry_id": k, "title": "Strands MIND check strands-9"} for k in store]}
        if action == "get":
            return {"content": store[item_id]}
        return {}

    @tool
    def mind_query(query: str, retrieve_only: bool = True) -> str:
        """Stand-in for MIND's mind_query."""
        return "index has not caught up"

    tools = [mind_remember, mind_query]
    writer = Agent(model=scripted.scripted_model("writer", marker="strands-9", color="jade"),
                   tools=tools, callback_handler=None)
    w = check.run_agent(writer, "save it", "strands-9")
    assert w["calls"][0]["args"]["action"] == "create"

    reader = Agent(model=scripted.scripted_model("reader", marker="strands-9"),
                   tools=tools, callback_handler=None)
    r = check.run_agent(reader, "what color?", "strands-9")
    assert [c["tool"] for c in r["calls"]] == ["mind_query", "mind_remember", "mind_remember"]
    assert r["final"] == "The favorite color for marker strands-9 is jade."
    assert all("_text" not in x for x in check.public(r)["results"])
