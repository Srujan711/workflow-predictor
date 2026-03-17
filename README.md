# workflow-predictor

![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)

**You wouldn't deploy code without knowing what database queries it runs. Why deploy an agent without knowing what LLM calls it makes?**

Workflow Predictor is a static analysis API for Python agentic workflows. Give it source code; it tells you what models get called, how many times, what tools fire, what it'll cost, and what risks to watch for — before you run a single token.

---

## How it works

```
Raw Python source
       ↓
   AST parser          ← framework-agnostic signature matching
       ↓
  Graph builder        ← infers execution graph from call order + routing
       ↓
  Path analyzer        ← enumerates possible execution paths
       ↓
  Risk detector        ← unbounded loops, missing exits, high cost, ...
       ↓
  Cost estimator       ← token ranges + USD cost per model
       ↓
  JSON prediction
```

No code is executed. No imports are resolved at runtime. Pure static analysis.

---

## Quick start

```bash
# Start the API + Postgres
docker-compose up

# Submit a workflow for analysis
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"code\": \"$(cat examples/simple_workflow.py | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))')\"}" \
  | jq .
```

---

## Example: simple agent

**Input** — [`examples/simple_workflow.py`](examples/simple_workflow.py)

A single-shot research agent: one LLM call, one tool, no loops.

**Output** — [`examples/simple_prediction.json`](examples/simple_prediction.json)

```json
{
  "framework_detected": "custom",
  "nodes": [
    { "id": "web_search",  "type": "tool", "confidence": 0.95 },
    { "id": "run_agent",   "type": "llm",  "model": "claude-sonnet-4-5", "confidence": 0.95 }
  ],
  "llm_call_range":  { "min": 1, "max": 1,  "likely": 1.0 },
  "tool_call_range": { "min": 0, "max": 0,  "likely": 0.0 },
  "network_calls": [
    { "call_type": "tool_decorator", "target": "web_search",       "estimated_latency_ms": 300  },
    { "call_type": "llm_api",        "target": "claude-sonnet-4-5","estimated_latency_ms": 3000 }
  ],
  "cost_estimate": {
    "min_cost_usd": 0.00675,
    "max_cost_usd": 0.04050,
    "likely_cost_usd": 0.01350
  },
  "confidence_score": 0.95,
  "risks": [
    {
      "code": "no_error_handling",
      "severity": "medium",
      "title": "No error handling on LLM calls"
    }
  ]
}
```

---

## Example: multi-agent with routing

**Input** — [`examples/medium_workflow.py`](examples/medium_workflow.py)

A researcher + writer pipeline with a conditional router. Two models, three tools.

The `network_calls` array is what makes this useful — it maps directly to what you'd see in your network tab or billing dashboard:

```json
"network_calls": [
  { "call_type": "llm_api",        "target": "claude-sonnet-4-5", "estimated_latency_ms": 3000 },
  { "call_type": "tool_decorator", "target": "web_search",        "estimated_latency_ms": 300  },
  { "call_type": "tool_decorator", "target": "read_document",     "estimated_latency_ms": 300  },
  { "call_type": "llm_api",        "target": "gpt-4o",            "estimated_latency_ms": 3000 },
  { "call_type": "tool_decorator", "target": "save_report",       "estimated_latency_ms": 300  }
]
```

Full output: [`examples/medium_prediction.json`](examples/medium_prediction.json)

---

## Example: supervisor loop with retry

**Input** — [`examples/complex_workflow.py`](examples/complex_workflow.py)

A supervisor → coder → reviewer loop. Three models, bounded retry, while loop.

```json
"risks": [
  {
    "code": "unbounded_loop",
    "severity": "critical",
    "title": "Unbounded loop detected",
    "node_id": "run_pipeline"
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

## API

### `POST /predict`

```json
{
  "code": "<raw Python source>",
  "save": true
}
```

Response: see [`models/prediction.py`](models/prediction.py) for the full schema.

### `GET /health`

```json
{ "status": "ok", "timestamp": "..." }
```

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
├── examples/       Sample workflows + their prediction outputs
└── tests/          Fixtures + unit/integration tests
```

---

## Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run tests
pytest tests/ -v

# Run API without Docker (needs a local Postgres or skip storage)
DATABASE_URL=postgresql://... uvicorn api.main:app --reload
```

Copy `.env.example` to `.env` and set `DATABASE_URL` before running with Docker.
