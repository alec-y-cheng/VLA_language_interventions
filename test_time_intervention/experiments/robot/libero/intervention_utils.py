"""Lightweight case, rewriter, and result utilities for language interventions."""

import hashlib
import json
import os
import random
import re
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path


DEFAULT_REWRITER_PROMPT = (
    "Rewrite the robot instruction as one short, direct instruction. Preserve the exact action, "
    "objects, spatial relations, destinations, and all constraints or negations. Remove only "
    "irrelevant wording. Do not add information. Return only the rewritten instruction."
)

# Output post-processing applied after the rewriter and before the policy.
#   none:      pass the rewriter's text through unchanged (apart from stripping surrounding whitespace).
#   canonical: match the surface form of LIBERO's training instructions: first line only, no label prefix such as
#              "Rewritten instruction:", no wrapping quotes, no trailing punctuation, single spaces, lowercase.
# OpenVLA-OFT already lowercases the instruction inside get_vla_action, but it keeps punctuation; the recorded pilot
# lost both episodes when the only change reaching the policy was a trailing period. "canonical" removes that
# formatting channel so optimization acts on wording, and it is identical for every rewriter it is applied to.
POSTPROCESSORS = ("none", "canonical")
_LABEL_PREFIX = re.compile(r"^(?:rewritten(?:\s+instruction)?|instruction|output|answer)\s*:\s*", re.IGNORECASE)
_QUOTES = "\"'`“”‘’"


def canonicalize_instruction(text):
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    text = lines[0] if lines else ""
    text = _LABEL_PREFIX.sub("", text).strip().strip(_QUOTES).strip()
    text = re.sub(r"[\s.!?;:,]+$", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower()


def postprocess_instruction(text, mode):
    if mode == "none":
        return text.strip()
    if mode == "canonical":
        return canonicalize_instruction(text)
    raise ValueError(f"Unknown rewriter postprocess mode {mode!r}; choose from {POSTPROCESSORS}")


def load_cases(path):
    cases = []
    case_ids = set()
    with open(path, encoding="utf-8") as case_file:
        for line_number, line in enumerate(case_file, 1):
            if not line.strip():
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error
            validate_case(case, f"{path}:{line_number}")
            if case["case_id"] in case_ids:
                raise ValueError(f"{path}:{line_number}: duplicate case_id {case['case_id']!r}")
            case_ids.add(case["case_id"])
            cases.append(case)
    if not cases:
        raise ValueError(f"No cases found in {path}")
    return cases


def validate_case(case, location="case"):
    if not isinstance(case, dict):
        raise ValueError(f"{location}: expected a JSON object")
    if not isinstance(case.get("case_id"), str) or not case["case_id"].strip():
        raise ValueError(f"{location}: case_id must be a nonempty string")
    for field in ("task_id", "state_index"):
        if type(case.get(field)) is not int or case[field] < 0:
            raise ValueError(f"{location}: {field} must be a nonnegative integer")
    if not isinstance(case.get("category"), str) or not case["category"].strip():
        raise ValueError(f"{location}: category must be a nonempty string")
    if case["category"] == "overall":
        raise ValueError(f"{location}: category 'overall' is reserved for summary results")
    if case.get("goal_relation") != "same":
        raise ValueError(
            f"{location}: goal_relation must be 'same'; changed goals or constraints need a custom evaluator"
        )
    if "instruction" in case and (not isinstance(case["instruction"], str) or not case["instruction"].strip()):
        raise ValueError(f"{location}: instruction must be a nonempty string when supplied")
    if "env_seed" in case and (type(case["env_seed"]) is not int or case["env_seed"] < 0):
        raise ValueError(f"{location}: env_seed must be a nonnegative integer")


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_results(path):
    records = []
    with open(path, encoding="utf-8") as result_file:
        for line_number, line in enumerate(result_file, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error
    return records


def prompt_hash(prompt):
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


class Rewriter:
    def __init__(self, mode, prompt=DEFAULT_REWRITER_PROMPT, model=None, base_url=None, command=None,
                 postprocess="none"):
        self.mode = mode
        self.prompt = prompt
        self.model = model
        self.base_url = base_url
        self.command = shlex.split(command) if command else None
        self.postprocess = postprocess
        self.cache = {}
        if postprocess not in POSTPROCESSORS:
            raise ValueError(f"Unknown rewriter postprocess mode {postprocess!r}; choose from {POSTPROCESSORS}")
        if mode == "openai" and (not model or not base_url):
            raise ValueError("The openai rewriter requires --rewriter-model and --rewriter-base-url")
        if mode == "command" and not self.command:
            raise ValueError("The command rewriter requires --rewriter-command")

    def rewrite(self, instruction, prompt=None):
        prompt = self.prompt if prompt is None else prompt
        key = (prompt, instruction)
        start = time.monotonic()
        if key in self.cache:
            result = dict(self.cache[key])
            result.update(cache_hit=True, elapsed_seconds=time.monotonic() - start, usage=None)
            return result
        usage = None
        if self.mode == "identity":
            text = instruction
        elif self.mode == "openai":
            text, usage = self._openai(instruction, prompt)
        elif self.mode == "command":
            completed = subprocess.run(
                self.command,
                input=json.dumps({"prompt": prompt, "instruction": instruction}),
                capture_output=True,
                text=True,
                check=True,
                timeout=300,
            )
            response = json.loads(completed.stdout)
            text = response["instruction"]
            usage = response.get("usage")
        else:
            raise ValueError(f"Unknown rewriter: {self.mode}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Rewriter returned an empty or non-string instruction")
        raw = text.strip()
        text = postprocess_instruction(raw, self.postprocess)
        if not text:
            raise ValueError(f"Rewriter output is empty after {self.postprocess!r} post-processing: {raw!r}")
        result = {"instruction": text, "raw_instruction": raw, "cache_hit": False,
                  "elapsed_seconds": time.monotonic() - start, "usage": usage}
        self.cache[key] = dict(result)
        return result

    def _openai(self, instruction, prompt):
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": instruction}],
            "temperature": 0,
        }
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get("OPENAI_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                data = json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"Rewriter HTTP {error.code}: {detail}") from error
        return data["choices"][0]["message"]["content"], data.get("usage")


def compare_results(baseline, intervention):
    def index(records, name):
        indexed = {}
        for record in records:
            if record.get("status") != "ok" or not isinstance(record.get("success"), bool):
                raise ValueError(f"{name} contains an error or missing success; resolve it before comparison")
            key = record["case_id"]
            if key in indexed:
                raise ValueError(f"{name} contains duplicate case_id {key!r}")
            indexed[key] = record
        return indexed

    left = index(baseline, "baseline")
    right = index(intervention, "intervention")
    if not left or left.keys() != right.keys():
        raise ValueError("Baseline and intervention must contain the same nonempty set of case IDs")
    grouped = defaultdict(
        lambda: {"count": 0, "baseline_successes": 0, "intervention_successes": 0, "improved": 0, "regressed": 0}
    )
    paired_clusters = defaultdict(lambda: defaultdict(list))
    paired_fields = (
        "task_suite", "checkpoint", "task_id", "state_index", "env_seed", "category", "original_instruction",
        "input_instruction", "goal_relation", "policy_config",
    )
    for key in left:
        before, after = left[key], right[key]
        for field in paired_fields:
            if field not in before or field not in after or before[field] != after[field]:
                raise ValueError(f"Case {key!r} has mismatched or missing paired field {field!r}")
        for category in ("overall", before["category"]):
            group = grouped[category]
            group["count"] += 1
            group["baseline_successes"] += int(before["success"])
            group["intervention_successes"] += int(after["success"])
            group["improved"] += int(not before["success"] and after["success"])
            group["regressed"] += int(before["success"] and not after["success"])
            cluster = (before["task_id"], before["state_index"], before["env_seed"])
            paired_clusters[category][cluster].append(int(after["success"]) - int(before["success"]))
    for category, group in grouped.items():
        group["baseline_rate"] = group["baseline_successes"] / group["count"]
        group["intervention_rate"] = group["intervention_successes"] / group["count"]
        group["paired_delta"] = group["intervention_rate"] - group["baseline_rate"]
        clusters = list(paired_clusters[category].values())
        rng = random.Random(7)
        bootstrap = []
        for _ in range(2000):
            sample = rng.choices(clusters, k=len(clusters))
            bootstrap.append(sum(sum(cluster) for cluster in sample) / sum(len(cluster) for cluster in sample))
        bootstrap.sort()
        group["paired_delta_cluster_bootstrap_95ci"] = [bootstrap[49], bootstrap[1949]]
        group["bootstrap_clusters"] = len(clusters)
    return dict(grouped)


def read_prompt(path):
    prompt = Path(path).read_text(encoding="utf-8") if path else DEFAULT_REWRITER_PROMPT
    if not prompt.strip():
        raise ValueError("Rewriter prompt must not be empty")
    return prompt.strip()
