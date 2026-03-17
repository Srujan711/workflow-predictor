"""
Medium workflow fixture: two agents, conditional routing, three tools.
A research + summarization pipeline where a router decides which agent handles the task.
"""

from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage

researcher_llm = ChatAnthropic(model="claude-sonnet-4-5")
writer_llm = ChatOpenAI(model="gpt-4o")


@tool
def web_search(query: str) -> str:
    """Search the web for recent information."""
    return f"Web results: {query}"


@tool
def read_document(path: str) -> str:
    """Read a document from disk."""
    with open(path) as f:
        return f.read()


@tool
def save_report(content: str, filename: str) -> str:
    """Save a report to disk."""
    with open(filename, "w") as f:
        f.write(content)
    return f"Saved to {filename}"


def route_task(task: str) -> str:
    """Router: decide whether the task needs research or just writing."""
    task_lower = task.lower()
    if any(kw in task_lower for kw in ["research", "find", "search", "what is", "who is"]):
        return "researcher"
    elif any(kw in task_lower for kw in ["write", "draft", "summarize", "compose"]):
        return "writer"
    else:
        return "researcher"


def researcher_agent(task: str) -> str:
    """Agent that researches a topic using web search and documents."""
    messages = [
        SystemMessage(content="You are a research assistant. Use tools to gather information."),
        HumanMessage(content=task),
    ]

    response = researcher_llm.invoke(
        messages,
        tools=[web_search, read_document],
    )

    if response.tool_calls:
        for tc in response.tool_calls:
            if tc["name"] == "web_search":
                result = web_search.invoke(tc["args"])
            elif tc["name"] == "read_document":
                result = read_document.invoke(tc["args"])
            messages.append(response)
            messages.append({"role": "tool", "content": result, "tool_call_id": tc["id"]})

        final = researcher_llm.invoke(messages)
        return final.content

    return response.content


def writer_agent(task: str, context: str = "") -> str:
    """Agent that writes and saves a report."""
    messages = [
        SystemMessage(content="You are a professional writer. Produce clear, structured reports."),
        HumanMessage(content=f"Task: {task}\n\nContext:\n{context}"),
    ]

    response = writer_llm.invoke(
        messages,
        tools=[save_report],
    )

    if response.tool_calls:
        for tc in response.tool_calls:
            save_report.invoke(tc["args"])
        return "Report saved."

    return response.content


def run_pipeline(task: str) -> str:
    """Main pipeline: route → agent → output."""
    destination = route_task(task)

    if destination == "researcher":
        research_output = researcher_agent(task)
        return writer_agent(f"Summarize the following research: {task}", context=research_output)
    elif destination == "writer":
        return writer_agent(task)
    else:
        return "Unknown routing destination"
