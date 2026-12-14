"""Constrained local ranking. Standalone stdlib client for Linux and WSL interop."""

import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("Ollama redirects disabled")


def request(endpoint, data=None):
    if endpoint not in ("version", "tags", "show", "ps", "generate"):
        raise ValueError("unknown local operation")
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/" + endpoint,
        data=json.dumps(data).encode() if data else None,
        headers={"Content-Type": "application/json"},
    )
    with client.open(req, timeout=120 if endpoint == "generate" else 10) as response:
        return json.load(response)


def local_model(model):
    if not model or "cloud" in model.lower():
        raise ValueError("select a local model")
    matches = [m for m in request("tags")["models"] if m["name"] == model]
    if len(matches) != 1:
        raise ValueError("supply an exact installed Ollama tag")
    tag = matches[0]
    show = request("show", {"model": model})
    if (
        any(
            item.get(key)
            for item in (tag, show)
            for key in ("remote_host", "remote_model")
        )
        or not show.get("model_info")
        or not re.fullmatch(r"[0-9a-f]{64}", tag["digest"])
    ):
        raise ValueError("requires a local model with weights and digest")
    return tag


def rank(model, choices, context, count, seed=42):
    """One constrained selection at a time. No retries or invented choices."""
    started = time.monotonic()
    available = list(choices)
    if (
        not 1 <= count <= len(available) <= 32
        or len(set(available)) != len(available)
        or not all(isinstance(s, str) and 0 < len(s) <= 64 for s in available)
    ):
        raise ValueError("invalid ranking scope")
    tag = local_model(model)
    version = request("version")["version"]
    if request("ps")["models"]:
        raise RuntimeError(
            "Ollama already has a loaded model. Wait for an idle server."
        )
    calls = []
    order = []
    try:
        for _ in range(count):
            prompt = (
                "Choose the fastest remaining CUDA implementation for this workload. "
                "Names encode backend-tile-warps-pipeline_stages. "
                + context
                + " Previously selected: "
                + json.dumps(order)
                + ". Remaining: "
                + json.dumps(available)
                + ". Return a JSON object with the single best remaining name as choice."
            )
            payload = {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "think": False,
                "keep_alive": "30s",
                "format": {
                    "type": "object",
                    "required": ["choice"],
                    "additionalProperties": False,
                    "properties": {
                        "choice": {"type": "string", "enum": available.copy()}
                    },
                },
                "options": {
                    "temperature": 0,
                    "num_ctx": 2048,
                    "num_predict": 96,
                    "seed": seed,
                },
            }
            result = request("generate", payload)
            if (
                result.get("done") is not True
                or result.get("done_reason") != "stop"
                or result.get("model") != model
                or result.get("eval_count", 0) <= 0
            ):
                raise ValueError("incomplete local generation")
            response = json.loads(result["response"])
            if (
                not isinstance(response, dict)
                or set(response) != {"choice"}
                or response["choice"] not in available
            ):
                raise ValueError("invalid model choice")
            resident = request("ps")["models"]
            if len(resident) != 1 or resident[0]["digest"] != tag["digest"]:
                raise RuntimeError("could not confirm isolated local inference")
            calls.append(
                {
                    "request": payload,
                    "response": {
                        k: result[k]
                        for k in (
                            "response",
                            "done_reason",
                            "eval_count",
                            "prompt_eval_count",
                            "total_duration",
                            "load_duration",
                            "prompt_eval_duration",
                            "eval_duration",
                        )
                    },
                    "size_vram": resident[0]["size_vram"],
                    "size": resident[0]["size"],
                }
            )
            order.append(response["choice"])
            available.remove(response["choice"])
    finally:
        # The server had to be idle before we started. Never evict unrelated models.
        release = request(
            "generate", {"model": model, "keep_alive": 0, "stream": False}
        )
        until = time.monotonic() + 20
        while request("ps")["models"]:
            if time.monotonic() >= until:
                raise RuntimeError("model still resident, refusing to benchmark")
            time.sleep(0.25)
    if release.get("done_reason") != "unload":
        raise RuntimeError("local model unload unconfirmed")
    return {
        "model": model,
        "digest": tag["digest"],
        "version": version,
        "parameters": tag["details"].get("parameter_size"),
        "quantization": tag["details"].get("quantization_level"),
        "choices": choices,
        "order": order,
        "calls": calls,
        "idle_before": True,
        "idle_after": True,
        "unload": release["done_reason"],
        "elapsed_s": time.monotonic() - started,
    }


def propose(host, **params):
    if host == "local":
        result = rank(**params)
    elif host == "windows" and sys.platform == "linux":
        # WSL NAT does not require exposing a Windows server to the network.
        path = subprocess.check_output(
            ["wslpath", "-w", str(Path(__file__).resolve())], text=True, timeout=10
        ).strip()
        run = subprocess.run(
            ["python.exe", "-I", "-S", path],
            input=json.dumps(params),
            text=True,
            capture_output=True,
            timeout=180 + 130 * params["count"],
        )
        if run.returncode:
            raise RuntimeError(
                "Windows Ollama client failed: " + run.stderr.strip().splitlines()[-1]
                if run.stderr.strip()
                else "Windows Ollama client unavailable"
            )
        result = json.loads(run.stdout)
    else:
        raise ValueError("use local on Linux or Windows, windows from WSL only")
    return {**result, "host": host}


if __name__ == "__main__":
    print(json.dumps(rank(**json.load(sys.stdin))))
