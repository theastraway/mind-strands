"""A Strands agent with long-term memory in MIND, over MIND's hosted MCP server.

    export MIND_API_KEY=mind_...
    python -m mind_agent "Remember that I prefer window seats."

Strands uses Amazon Bedrock by default (AWS credentials from your environment).
Set MIND_STRANDS_MODEL to a Bedrock model id, or pass any Strands model object
to build_agent().
"""

from __future__ import annotations

import os

from strands import Agent
from strands.tools.mcp import MCPClient

DEFAULT_MIND_MCP_URL = "https://www.m-i-n-d.ai/mcp"

# The memory tools. Pass tools=None to give the agent every MIND tool.
MEMORY_TOOLS = ("mind_context", "mind_query", "mind_remember")

SYSTEM_PROMPT = """You have long-term memory in MIND.
- When the user tells you something worth keeping, save it with mind_remember
  (type "entry", a plain title, the fact in the content).
- Before you answer a question about the user's past, look it up in MIND.
  Use mind_query first. mind_query searches MIND's index, which can lag a
  brand-new memory by a few minutes. If it finds nothing, call mind_remember
  with action "search" and a distinctive phrase, then action "get" on the id.
- Never invent a memory. If MIND has nothing, say so."""


def mind_api_key() -> str:
    key = os.environ.get("MIND_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "Set MIND_API_KEY. Create a key at https://m-i-n-d.ai under"
            " Settings, Developer, API Keys."
        )
    return key


def mind_client(
    tools: tuple[str, ...] | None = MEMORY_TOOLS,
    url: str | None = None,
) -> MCPClient:
    """An MCP client for MIND's hosted server, authenticated from MIND_API_KEY.

    The key is read here, when you build the client, never at import, so the
    module loads (for tests and tooling) without a key.
    """
    return MCPClient(
        url=url or os.environ.get("MIND_MCP_URL", DEFAULT_MIND_MCP_URL),
        headers={"Authorization": f"Bearer {mind_api_key()}"},
        tool_filters={"allowed": list(tools)} if tools is not None else None,
        startup_timeout=30,
    )


def build_agent(
    model=None,
    *,
    name: str = "mind_memory_agent",
    system_prompt: str = SYSTEM_PROMPT,
    tools: tuple[str, ...] | None = MEMORY_TOOLS,
    client: MCPClient | None = None,
    **kwargs,
) -> Agent:
    """A Strands Agent with MIND as a tool provider.

    By default the Agent starts and stops its own MCP client. To share one
    connection between several agents, start it yourself
    (`with mind_client() as client:`) and pass `client`; the agent then gets
    that client's tools.
    """
    if model is None:
        model = os.environ.get("MIND_STRANDS_MODEL") or None  # None: Strands default
    mind_tools = client.list_tools_sync() if client is not None else [mind_client(tools)]
    return Agent(
        model=model,
        name=name,
        system_prompt=system_prompt,
        tools=mind_tools,
        **kwargs,
    )
