"""
Complex workflow fixture: loops, dynamic routing, multiple models, retry logic.
A multi-agent system with a supervisor, worker agents, and reflection/retry loop.
"""

import time
from tenacity import retry, stop_after_attempt, wait_exponential
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

supervisor_llm = ChatAnthropic(model="claude-opus-4-6")
coder_llm = ChatOpenAI(model="gpt-4o")
reviewer_llm = ChatAnthropic(model="claude-sonnet-4-5")

MAX_ITERATIONS = 5


@tool
def run_code(code: str) -> str:
    """Execute Python code and return stdout/stderr."""
    import subprocess
    result = subprocess.run(["python", "-c", code], capture_output=True, text=True, timeout=10)
    return result.stdout + result.stderr


@tool
def read_file(path: str) -> str:
    """Read a file from the filesystem."""
    with open(path) as f:
        return f.read()


@tool
def write_file(path: str, content: str) -> str:
    """Write content to a file."""
    with open(path, "w") as f:
        f.write(content)
    return f"Written to {path}"


@tool
def search_docs(query: str) -> str:
    """Search internal documentation."""
    return f"Docs results for: {query}"


def supervisor_decide(task: str, history: list) -> str:
    """
    Supervisor agent: dynamically decides the next step.
    Returns one of: 'coder', 'reviewer', 'done', 'retry'
    """
    history_text = "\n".join([f"- {h}" for h in history])
    messages = [
        SystemMessage(content=(
            "You are a supervisor orchestrating a coding task. "
            "Given the task and history, decide the next step. "
            "Respond with exactly one word: 'coder', 'reviewer', 'done', or 'retry'."
        )),
        HumanMessage(content=f"Task: {task}\n\nHistory:\n{history_text}\n\nNext step?"),
    ]

    response = supervisor_llm.invoke(messages)
    decision = response.content.strip().lower()

    if decision not in ("coder", "reviewer", "done", "retry"):
        return "coder"
    return decision


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def coder_agent(task: str, feedback: str = "") -> str:
    """Agent that writes code, with retry on failure."""
    prompt = f"Task: {task}"
    if feedback:
        prompt += f"\n\nPrevious feedback to address:\n{feedback}"

    messages = [
        SystemMessage(content="You are an expert Python developer. Write clean, tested code."),
        HumanMessage(content=prompt),
    ]

    response = coder_llm.invoke(
        messages,
        tools=[read_file, write_file, search_docs],
    )

    if response.tool_calls:
        results = []
        for tc in response.tool_calls:
            if tc["name"] == "read_file":
                results.append(read_file.invoke(tc["args"]))
            elif tc["name"] == "write_file":
                results.append(write_file.invoke(tc["args"]))
            elif tc["name"] == "search_docs":
                results.append(search_docs.invoke(tc["args"]))

        messages.append(response)
        messages.append({"role": "tool", "content": str(results)})
        final = coder_llm.invoke(messages)
        return final.content

    return response.content


def reviewer_agent(code: str) -> dict:
    """Agent that reviews code and returns pass/fail with feedback."""
    messages = [
        SystemMessage(content=(
            "You are a code reviewer. Review the code and respond with JSON: "
            '{"passed": true/false, "feedback": "..."}'
        )),
        HumanMessage(content=f"Review this code:\n\n{code}"),
    ]

    response = reviewer_llm.invoke(
        messages,
        tools=[run_code],
    )

    if response.tool_calls:
        for tc in response.tool_calls:
            if tc["name"] == "run_code":
                run_result = run_code.invoke(tc["args"])
                messages.append(response)
                messages.append({"role": "tool", "content": run_result})

        final = reviewer_llm.invoke(messages)
        content = final.content
    else:
        content = response.content

    try:
        import json
        return json.loads(content)
    except Exception:
        return {"passed": False, "feedback": content}


def run_pipeline(task: str) -> str:
    """
    Main loop: supervisor drives the pipeline until done or max iterations.
    This contains the core loop/retry logic.
    """
    history = []
    last_code = ""
    last_feedback = ""
    iteration = 0

    while iteration < MAX_ITERATIONS:
        iteration += 1
        next_step = supervisor_decide(task, history)
        history.append(f"Iteration {iteration}: supervisor → {next_step}")

        if next_step == "done":
            return last_code

        elif next_step == "retry":
            time.sleep(1)
            continue

        elif next_step == "coder":
            last_code = coder_agent(task, feedback=last_feedback)
            history.append(f"Coder produced output ({len(last_code)} chars)")

        elif next_step == "reviewer":
            review = reviewer_agent(last_code)
            if review.get("passed"):
                history.append("Reviewer: PASSED")
                return last_code
            else:
                last_feedback = review.get("feedback", "")
                history.append(f"Reviewer: FAILED — {last_feedback}")

    return f"Max iterations reached. Last output:\n{last_code}"
