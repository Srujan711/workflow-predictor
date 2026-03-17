# workflow-predictor

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![Tests](https://img.shields.io/badge/tests-47%20passing-brightgreen)

**You wouldn't deploy code without knowing what database queries it runs. Why deploy an agent without knowing what LLM calls it makes?**

Workflow Predictor is a static analysis API for Python agentic workflows. Give it source code; it tells you what models get called, how many times, what tools fire, what it'll cost, and what risks to watch for — before you run a single token.

The submitted code is never executed, imported, evaluated, or written to disk. Pure AST analysis.

Tested against: **LangGraph · CrewAI · AutoGen · direct Anthropic/OpenAI SDK · custom pipelines**

---

## Quick start

```bash
# Start the API + Postgres
docker-compose up

# Submit a workflow
python3 examples/submit.py examples/simple_workflow.py
```

---

## Example: simple agent

**Input** — [`examples/simple_workflow.py`](examples/simple_workflow.py)

A single-shot research agent: one LLM call, one web search tool, no loops.

**Output** — [`examples/simple_prediction.json`](examples/simple_prediction.json)

```json
{
  "framework_detected": "custom",
  "nodes": [
    { "id": "web_search", "type": "tool", "confidence": 0.95 },
    { "id": "run_agent",  "type": "llm",  "model": "claude-sonnet-4-5", "confidence": 0.95 }
  ],
  "llm_call_range": { "min": 1, "max": 1, "likely": 1.0 },
  "network_calls": [
    { "call_type": "tool_decorator", "target": "web_search",        "estimated_latency_ms": 300  },
    { "call_type": "llm_api",        "target": "claude-sonnet-4-5", "estimated_latency_ms": 3000 }
  ],
  "cost_estimate": {
    "min_cost_usd": 0.00675,
    "max_cost_usd": 0.04050,
    "likely_cost_usd": 0.01350
  },
  "confidence_score": 0.95,
  "risks": [
    { "code": "no_error_handling", "severity": "medium", "title": "No error handling on LLM calls" }
  ]
}
```

---

## Example: multi-agent with routing

**Input** — [`examples/medium_workflow.py`](examples/medium_workflow.py)

A researcher + writer pipeline with a conditional router. Two models (Claude + GPT-4o), three tools.

The `network_calls` array maps directly to what you'd see in your billing dashboard or network tab:

```json
"network_calls": [
  { "call_type": "llm_api",        "target": "claude-sonnet-4-5", "estimated_latency_ms": 3000 },
  { "call_type": "tool_decorator", "target": "web_search",        "estimated_latency_ms": 300  },
  { "call_type": "tool_decorator", "target": "read_document",     "estimated_latency_ms": 300  },
  { "call_type": "llm_api",        "target": "gpt-4o",            "estimated_latency_ms": 3000 },
  { "call_type": "tool_decorator", "target": "save_report",       "estimated_latency_ms": 300  }
],
"tool_call_range": { "min": 1, "max": 3, "likely": 2.3 }
```

Full output: [`examples/medium_prediction.json`](examples/medium_prediction.json)

---

## Example: supervisor loop with retry

**Input** — [`examples/complex_workflow.py`](examples/complex_workflow.py)

A supervisor → coder → reviewer loop. Three models (claude-opus-4-6, gpt-4o, claude-sonnet-4-5), bounded `@retry`, and a `while` loop.

```json
"risks": [
  {
    "code": "unbounded_loop",
    "severity": "critical",
    "title": "Unbounded loop detected",
    "node_id": "run_pipeline",
    "suggestion": "Add a max_iterations guard and ensure every loop path can reach it."
  },
  {
    "code": "high_cost_path",
    "severity": "medium",
    "title": "High-cost execution path",
    "description": "Node 'supervisor_decide' uses 'claude-opus-4-6'..."
  }
],
"cost_estimate": {
  "min_cost_usd": 0.0285,
  "max_cost_usd": 0.4278,
  "likely_cost_usd": 0.0855
}
```

Full output: [`examples/complex_prediction.json`](examples/complex_prediction.json)

---

## How it works

```
Raw Python source
       ↓
   AST parser          ← two-pass: build import map, then walk function bodies
       ↓
  Graph builder        ← infer edges from call order, routing returns, loop back-edges
       ↓
  Path analyzer        ← DFS enumeration of execution paths (bounded, cycle-aware)
       ↓
  Risk detector        ← unbounded loops, missing exits, dynamic routing, high cost
       ↓
  Cost estimator       ← token ranges + USD cost per model from knowledge/model_costs.json
       ↓
  JSON prediction
```

Detection is framework-agnostic: instead of looking for `StateGraph.add_node()`, it looks for patterns that mean "an LLM is called here" — import map resolution, constructor kwargs, decorator patterns, routing return shapes.

---

## API

### `POST /predict`

```json
{ "code": "<raw Python source>", "save": true }
```

Response fields: `nodes`, `edges`, `llm_call_range`, `tool_call_range`, `network_calls`, `risks`, `cost_estimate`, `confidence_score`. Full schema: [`models/prediction.py`](models/prediction.py).

### `GET /health`

```json
{ "status": "ok", "timestamp": "..." }
```

---

## Limitations

- **Dynamic imports** (`importlib`, `__import__`) are flagged as unknown but not resolved
- **Variable-referenced tool lists** (`tools=my_tools_var`) are not traced — use inline lists (`tools=[search, read]`) for accurate tool counts
- **Lambda-defined agents** and **async generators** are not yet detected
- **Runtime-decided routing** (LLM picks the next node from free text) is flagged as dynamic routing but cannot be predicted statically

---

## Project structure

```
workflow-predictor/
├── api/            FastAPI app, routes, validation middleware
├── core/           Analysis pipeline (parser → graph → paths → risks → cost)
├── models/         Pydantic schemas + internal data structures
├── signatures/     Framework-agnostic detection patterns
├── knowledge/      Model pricing + tool latency reference data
├── storage/        Postgres persistence
├── examples/       Sample workflows + their prediction outputs + submit.py
└── tests/          Fixtures + unit/integration tests
```

---

## Development

```bash
pip install -r requirements.txt
pytest tests/ -v

# Run without Docker (storage is best-effort; API works without Postgres)
uvicorn api.main:app --reload
```

Copy `.env.example` to `.env` and set `DATABASE_URL` before running with Docker.
