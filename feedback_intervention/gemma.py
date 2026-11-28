"""Prompt Gemma through the local vLLM server and save auditable generation records."""

import base64
import json
import urllib.request
from pathlib import Path

from .common import MODEL, SEED, digest


class InvalidGemmaResponse(ValueError):
    def __init__(self, message, audit):
        super().__init__(message)
        self.audit = audit


def chat(api_base, system, user, images=(), max_tokens=1024, schema=None):
    content = []
    for path in images:
        encoded = base64.b64encode(Path(path).read_bytes()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}})
    content.append({"type": "text", "text": user})
    payload = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
        "temperature": 0,
        "seed": SEED,
        "max_tokens": max_tokens,
    }
    if schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "feedback_response", "strict": True, "schema": schema},
        }
    request = urllib.request.Request(
        f"{api_base.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        reply = json.load(response)
    choice = reply["choices"][0]
    raw = (choice["message"].get("content") or "").strip()
    audit = {
        "system": system, "user": user, "image_sha256": [digest(path) for path in images],
        "raw_response": raw, "response_id": reply.get("id"), "usage": reply.get("usage"),
        "finish_reason": choice.get("finish_reason"),
    }
    if not raw or choice.get("finish_reason") == "length":
        raise InvalidGemmaResponse(f"Incomplete Gemma response from {reply.get('id')}.", audit)
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.partition("\n")[2].rsplit("```", 1)[0]
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise InvalidGemmaResponse(f"Gemma response was not valid JSON: {exc}", audit) from exc
    if not isinstance(parsed, dict):
        raise InvalidGemmaResponse("Gemma must return one JSON object.", audit)
    return parsed, audit


def warmup_packet(records, task_id):
    cohort = [record for record in records if record["task_id"] == task_id]
    failures = [record for record in cohort if record["outcome"] == "policy_failure"]
    successful = [record for record in cohort if record["outcome"] == "success"][:2]

    def brief(record):
        return {"id": record["id"], "checks": record["checks"],
                "trajectory_summary": record["trajectory_summary"]}

    return cohort[0]["task_instruction"], failures, {
        "failed_attempts": [brief(record) for record in failures],
        "successful_examples": [brief(record) for record in successful],
    }


def verified_image(record):
    path = record["terminal_image"]
    if not path or digest(path) != record["terminal_image_sha256"]:
        raise ValueError(f"Missing or changed terminal image for {record['id']}.")
    return path
