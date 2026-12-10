# MIND for Strands Agents

Long-term memory for [Strands Agents](https://strandsagents.com/) with [MIND](https://m-i-n-d.ai).

Strands agents can call MCP tools natively, so MIND works through its hosted MCP server, and the only thing you install is `strands-agents`. Your agent gets two memory tools: `mind_remember` saves facts and `mind_query` recalls them. That memory persists across sessions, agents and runtimes.

This repo has:

- **An agent**, [`mind_agent/agent.py`](mind_agent/agent.py): a Strands `Agent` with MIND as an `MCPClient` tool provider.
- **A live remember-then-recall check**, [`mind_check/check.py`](mind_check/check.py), that runs in three steps:
  1. A writer agent saves a marker and a random color to MIND.
  2. A fresh reader agent, with an empty message history, is asked for the color. It tries `mind_query` first. `mind_query` searches MIND's index, which can lag a brand-new memory by a few minutes, so the reader then falls back to `mind_remember` `search`, then `get`.
  3. The run passes only if the reader called MIND and answered with the right color. The test memory is then deleted with a direct tool call (`agent.tool.mind_remember(...)`).

## Setup

You need a MIND API key. Create one at [m-i-n-d.ai](https://m-i-n-d.ai) under Settings, Developer, API Keys.

```bash
git clone https://github.com/theastraway/mind-strands && cd mind-strands
python -m venv .venv && . .venv/bin/activate
pip install -e .                     # strands-agents
export MIND_API_KEY=mind_...         # never commit this
```

## The agent

```python
import os
from strands import Agent
from strands.tools.mcp import MCPClient

mind = MCPClient(
    url="https://www.m-i-n-d.ai/mcp",
    headers={"Authorization": f"Bearer {os.environ['MIND_API_KEY']}"},
    tool_filters={"allowed": ["mind_context", "mind_query", "mind_remember"]},
)

agent = Agent(
    system_prompt="You have long-term memory in MIND. Save what matters with "
                  "mind_remember and look things up with mind_query.",
    tools=[mind],  # the agent starts and stops the MCP connection
)

agent("Remember that I prefer window seats.")
```

Strands uses Amazon Bedrock by default, so it needs AWS credentials. Set `MIND_STRANDS_MODEL` to a Bedrock model id, or pass any Strands model provider (Anthropic, OpenAI, Ollama, LiteLLM and others) as `model=`. Drop `tool_filters` to give the agent all of MIND's tools (to-dos, contacts, projects and more).

```bash
python -m mind_agent "Remember that I prefer window seats."
python -m mind_agent "Where do I like to sit on a plane?"
```

To share one MIND connection between several agents, start the client yourself and hand each agent its tools:

```python
from mind_agent.agent import build_agent, mind_client

with mind_client() as client:
    writer = build_agent(client=client)
    reader = build_agent(client=client)
```

## Remember, then recall

```bash
python -m mind_check.check
```

By default the check uses a scripted model, a small Strands `Model` subclass. It plays the model's part inside the real Strands event loop (`Agent`, `MCPClient`, MIND's MCP server). It streams the same tool-use events a model would, then reads MIND's results to decide the next step. It never sees the expected color, so it can only pass by reading MIND. It needs no model key and costs nothing.

To run it with a real model, set `MIND_STRANDS_MODEL` to a Bedrock model id:

```bash
MIND_STRANDS_MODEL=<bedrock-model-id> python -m mind_check.check
```

| Env | Default | What it does |
| --- | --- | --- |
| `MIND_API_KEY` | required | Your MIND key. Never printed. |
| `MIND_STRANDS_MODEL` | `scripted` in the check, the Strands default in the agent | A Bedrock model id. |
| `READ_ATTEMPTS`, `READ_WAIT_SECONDS` | `3`, `10` | How many times the reader retries, and how long it waits between attempts. |
| `KEEP_TEST_MEMORY` | unset | Set to `1` to keep the test entry, titled `Strands MIND check <marker>`. |
| `TRANSCRIPT` | unset | Path for a JSON transcript. |
| `MIND_MCP_URL` | `https://www.m-i-n-d.ai/mcp` | MIND MCP endpoint. |

The transcript records tool names, arguments and result sizes. It leaves out the text of MIND's results, because `mind_query` returns private context from your knowledge graph.

## Verified run

December 10, 2026 (UTC), against m-i-n-d.ai, Strands Agents 1.69. Full transcript: [`verified/scripted-2026-12-10.json`](verified/scripted-2026-12-10.json).

```text
MIND MCP tools offered: mind_context, mind_query, mind_remember
writer saved 'Strands MIND check strands-e85271cb' (id 53a52355-...)
  reader: mind_query             -> 33,714 chars, marker not found
  reader: mind_remember search   -> 449 chars, marker found
  reader: mind_remember get      -> 500 chars, marker found
reader attempt 1: 'The favorite color for marker strands-e85271cb is jade.' -> reader recalled the right color from MIND
cleanup: deleted
PASS - reader recalled the right color from MIND
```

A follow-up search for the marker returned no entries, which confirms the cleanup worked.

## Tests

```bash
pip install -e ".[test]" && pytest -q
```

The tests run offline. They cover:

- the MCP client's URL, auth header and tool filter;
- the scripted reader's query, then search, then get path;
- the stream events the scripted model emits;
- a full Strands event loop against local stand-ins for MIND.

CI runs them on Python 3.11 to 3.13. The live check runs in CI only when the repo has a `MIND_API_KEY` secret. Without that secret, CI skips the job.

## Links

- MIND: https://m-i-n-d.ai
- Strands Agents MCP tools: https://strandsagents.com/latest/documentation/docs/user-guide/concepts/tools/mcp-tools/
- MIND for PydanticAI: https://github.com/theastraway/mind-pydantic-ai
- MIND for ADK: https://github.com/theastraway/mind-google-adk

MIT licensed. Maintained by Astra AI, the makers of MIND.
