"""
Submit a workflow file to the predictor API and print the result.

Usage:
    python3 examples/submit.py examples/simple_workflow.py
    python3 examples/submit.py examples/medium_workflow.py
    python3 examples/submit.py examples/complex_workflow.py
"""

import json
import sys
import urllib.request
import urllib.error

API_URL = "http://localhost:8000/predict"


def submit(path: str) -> None:
    code = open(path).read()
    body = json.dumps({"code": code}).encode()

    req = urllib.request.Request(
        API_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req) as resp:
            result = json.loads(resp.read())
            print(json.dumps(result, indent=2))
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode()}", file=sys.stderr)
        sys.exit(1)
    except urllib.error.URLError as e:
        print(f"Could not connect to {API_URL}: {e.reason}", file=sys.stderr)
        print("Is the API running? Try: docker-compose up", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: python3 {sys.argv[0]} <workflow_file.py>", file=sys.stderr)
        sys.exit(1)
    submit(sys.argv[1])
