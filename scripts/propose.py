"""Ask a running local Ollama instance for an ordering. No remote endpoints."""

import argparse
import json
import urllib.request
from pathlib import Path


def propose(model: str, choices: list[str], context: str) -> dict:
    if not choices or len(choices) > 32:
        raise ValueError("provide 1 to 32 eligible names")
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = "http://127.0.0.1:11434/api/"
    with client.open(url + "tags", timeout=5) as response:
        if (
            model not in [m["name"] for m in json.load(response)["models"]]
            or "cloud" in model.lower()
        ):
            raise ValueError("select an installed local model")
    prompt = f"Rank GPU kernel configurations for {context}. Names encode backend-tile-warps-stages. Return a JSON list of distinct names from {choices}."
    payload = {
        "model": model,
        "prompt": prompt,
        "format": {
            "type": "array",
            "items": {"type": "string", "enum": choices},
            "minItems": 1,
            "maxItems": len(choices),
        },
        "stream": False,
        "keep_alive": 0,
        "options": {"temperature": 0, "num_predict": 512},
    }
    req = urllib.request.Request(
        url + "generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with client.open(req, timeout=180) as response:
        data = json.load(response)
    order = json.loads(data["response"])
    if (
        not isinstance(order, list)
        or not order
        or any(c not in choices for c in order)
        or len(set(order)) != len(order)
    ):
        raise ValueError("bad proposal")
    return {"request": payload, "response": data, "order": order}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("context")
    p.add_argument("names", nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = propose(a.model, a.names, a.context)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".log.json").write_text(json.dumps(result, indent=2))
    a.out.write_text(json.dumps(result["order"]))
