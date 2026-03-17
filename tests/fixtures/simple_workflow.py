"""
Simple workflow fixture: single agent, one tool, no loops.
A basic research assistant that searches the web and answers a question.
"""

from anthropic import Anthropic
from langchain.tools import tool

client = Anthropic()


@tool
def web_search(query: str) -> str:
    """Search the web for information."""
    # Simulated search
    return f"Search results for: {query}"


def run_agent(question: str) -> str:
    """Single-shot agent that uses web search to answer a question."""
    tools = [
        {
            "name": "web_search",
            "description": "Search the web for information",
            "input_schema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        }
    ]

    messages = [{"role": "user", "content": question}]

    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        tools=tools,
        messages=messages,
    )

    if response.stop_reason == "tool_use":
        tool_use_block = next(b for b in response.content if b.type == "tool_use")
        tool_result = web_search(tool_use_block.input["query"])

        messages += [
            {"role": "assistant", "content": response.content},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_use_block.id,
                        "content": tool_result,
                    }
                ],
            },
        ]

        final_response = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=1024,
            tools=tools,
            messages=messages,
        )
        return final_response.content[0].text

    return response.content[0].text
