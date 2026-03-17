"""
Tool call detection patterns.

Identifies functions/calls that represent agent tools:
  - decorated with @tool or similar
  - passed via tools=[] argument
  - HTTP calls, file I/O, subprocess, DB queries
"""

from dataclasses import dataclass


@dataclass
class ToolDecoratorPattern:
    """A decorator pattern that marks a function as a tool."""
    decorator_name: str
    source_module: str  # expected import origin, empty = any


# Decorators that denote a tool function
TOOL_DECORATOR_PATTERNS: list[ToolDecoratorPattern] = [
    ToolDecoratorPattern("tool", "langchain.tools"),
    ToolDecoratorPattern("tool", "langchain_core.tools"),
    ToolDecoratorPattern("tool", "crewai.tools"),
    ToolDecoratorPattern("tool", ""),            # any @tool
    ToolDecoratorPattern("function_tool", ""),   # OpenAI Agents SDK
    ToolDecoratorPattern("action", ""),
    ToolDecoratorPattern("skill", ""),
]

# Keyword argument names in LLM call sites that pass tool lists
TOOL_LIST_KWARGS: list[str] = [
    "tools",
    "functions",
    "actions",
    "available_tools",
]

# HTTP call patterns — definitive tool signals
HTTP_CALL_PATTERNS: dict[str, list[str]] = {
    "requests": ["get", "post", "put", "patch", "delete", "request"],
    "httpx": ["get", "post", "put", "patch", "delete", "request"],
    "aiohttp": ["get", "post", "put", "patch", "delete", "request"],
    "urllib.request": ["urlopen", "urlretrieve"],
    "urllib3": ["request", "urlopen"],
}

# File I/O patterns — tool signal
FILE_IO_BUILTINS: list[str] = ["open"]
FILE_IO_MODULES: dict[str, list[str]] = {
    "os": ["remove", "rename", "listdir", "makedirs", "mkdir"],
    "os.path": ["exists", "isfile", "isdir"],
    "shutil": ["copy", "move", "rmtree"],
    "pathlib": ["read_text", "write_text", "mkdir"],
}

# Subprocess / shell execution
SUBPROCESS_PATTERNS: dict[str, list[str]] = {
    "subprocess": ["run", "call", "check_output", "Popen"],
    "os": ["system", "popen"],
}

# Database query patterns
DATABASE_PATTERNS: dict[str, list[str]] = {
    "psycopg2": ["execute", "executemany", "fetchone", "fetchall"],
    "asyncpg": ["execute", "fetch", "fetchrow", "fetchval"],
    "sqlalchemy": ["execute", "query"],
    "sqlite3": ["execute", "executemany"],
    "motor": ["find", "find_one", "insert_one", "update_one"],
    "pymongo": ["find", "find_one", "insert_one", "update_one"],
}

# Search / retrieval patterns
RETRIEVAL_PATTERNS: dict[str, list[str]] = {
    "pinecone": ["query", "upsert"],
    "chromadb": ["query", "add", "get"],
    "weaviate": ["query", "get"],
    "qdrant_client": ["search", "upsert"],
    "faiss": ["search"],
}

# Method names that suggest tool invocation on an unresolved object
TOOL_METHOD_HINTS: list[str] = [
    "run", "execute", "call", "invoke",
    "search", "fetch", "query", "lookup",
]

# Dict keys that suggest a tool definition structure
TOOL_DICT_KEYS: set[str] = {"name", "description", "input_schema", "parameters", "function"}
TOOL_DICT_MIN_KEYS = 2   # need at least this many matching keys to flag as tool definition


def looks_like_tool_dict(keys: set[str]) -> bool:
    """Check if a dict literal's keys match a tool definition schema."""
    return len(keys & TOOL_DICT_KEYS) >= TOOL_DICT_MIN_KEYS
