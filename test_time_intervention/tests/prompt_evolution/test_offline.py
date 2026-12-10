"""Offline tests for the LIBERO-Para case builder, rewriter post-processing and optimizer plumbing.

Run from anywhere: python tests/prompt_evolution/test_offline.py /path/to/openvla-oft
Needs only the standard library and the repository (including LIBERO/ BDDL files); no GPU, model, GEPA or PromptBreeder.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(REPO))
CANON = REPO / "LIBERO/libero/libero/bddl_files/libero_goal"
PY = sys.executable
ENV = dict(os.environ, PYTHONPATH=str(REPO))

from experiments.robot.libero import libero_para_cases as lpc  # noqa: E402
from experiments.robot.libero.intervention_utils import (  # noqa: E402
    Rewriter, canonicalize_instruction, load_cases, load_results)
from experiments.robot.libero import optimize_interventions as oi  # noqa: E402

failures = []


def check(name, condition, detail=""):
    print(("PASS " if condition else "FAIL ") + name + (f"  [{detail}]" if detail and not condition else ""))
    if not condition:
        failures.append(name)


def run(*args, expect_ok=True):
    proc = subprocess.run([PY, "-m", *args], cwd=REPO, env=ENV, capture_output=True, text=True)
    if expect_ok and proc.returncode != 0:
        print(proc.stdout[-3000:], proc.stderr[-3000:])
    return proc


def with_language(text, language):
    return re.sub(r"\(:language [^)]*\)", f"(:language {language})", text, count=1)


# ---- canonicalization --------------------------------------------------------------------------------------------
cases = {
    "Open the middle drawer of the cabinet.": "open the middle drawer of the cabinet",
    '"Put the bowl on the stove."\n': "put the bowl on the stove",
    "Rewritten instruction: Turn on the stove!": "turn on the stove",
    "put  the bowl\ton the plate ?? ": "put the bowl on the plate",
    "Push the plate to the front of the stove.\nThis keeps the goal.": "push the plate to the front of the stove",
    "“Put the cream cheese in the bowl”": "put the cream cheese in the bowl",
    "open the top drawer and put the bowl inside": "open the top drawer and put the bowl inside",
}
for raw, want in cases.items():
    got = canonicalize_instruction(raw)
    check(f"canonicalize {raw!r}", got == want, f"got {got!r}")
r = Rewriter("identity", postprocess="canonical")
out = r.rewrite("Could you turn on the stove?")
check("identity+canonical strips question mark", out["instruction"] == "could you turn on the stove",
      out["instruction"])
check("raw rewrite retained", out["raw_instruction"] == "Could you turn on the stove?")
r_none = Rewriter("identity")
check("identity+none unchanged", r_none.rewrite("Turn on the stove.")["instruction"] == "Turn on the stove.")
try:
    Rewriter("identity", postprocess="bogus")
    check("bad postprocess rejected", False)
except ValueError:
    check("bad postprocess rejected", True)

# ---- BDDL parser on all canonical files ---------------------------------------------------------------------------
canonical = lpc.load_canonical(str(CANON), list(lpc.LIBERO_GOAL_TASKS))
check("10 canonical tasks load", len(canonical) == 10)
check("canonical language parsed", canonical[1]["bddl_language"] == "Put the bowl on the stove",
      canonical[1]["bddl_language"])
goals = {task["sections"][":goal"] for task in canonical}
check("10 distinct goals", len(goals) == 10)

# ---- synthetic LIBERO-Para tree -----------------------------------------------------------------------------------
tmp = Path(tempfile.mkdtemp())
para = tmp / "para" / "bddl_files"
groups = ["obj_none/act_question", "obj_habitual/act_hint", "obj_contextual/act_need"]
templates = {
    "obj_none/act_question": "Could you {x}?",
    "obj_habitual/act_hint": "It would help if someone would {x}.",
    "obj_contextual/act_need": "I need you to {x} (carefully), please",
}
expected = 0
for task in canonical:
    text = Path(task["path"]).read_text()
    base = task["instruction"]
    for group in groups:
        for k in range(20):
            out_dir = para / group
            out_dir.mkdir(parents=True, exist_ok=True)
            lang = templates[group].format(x=base) + f" now {k}"
            (out_dir / f"{task['task_name']}_{k}.bddl").write_text(with_language(text, lang))
            expected += 1
# A paraphrase file whose language equals the canonical instruction: skipped.
first = Path(canonical[0]["path"]).read_text()
(para / "obj_none" / "copy_of_canonical.bddl").write_text(with_language(first, "Open the middle drawer of the cabinet."))
# Exact duplicate paraphrase in another file: merged.
(para / "obj_none" / "dup.bddl").write_text(with_language(first, "Could you open the middle drawer of the cabinet? now 0"))
# Goal changed to another task's goal -> maps elsewhere only if all sections equal; here init also differs -> reject.
bad_goal = first.replace("(Open wooden_cabinet_1_middle_region)", "(Open wooden_cabinet_1_bottom_region)")
check("goal edit applied", bad_goal != first)
(para / "obj_none" / "changed_goal.bddl").write_text(with_language(bad_goal, "open the bottom drawer"))
# Same goal, different scene init -> reject.
bad_init = first.replace("(On plate_1 main_table_plate_region)", "(On plate_1 main_table_stove_front_region)")
check("init edit applied", bad_init != first)
(para / "obj_none" / "changed_init.bddl").write_text(with_language(bad_init, "open the middle drawer, plate moved"))
# Malformed.
(para / "obj_none" / "broken.bddl").write_text("(define (problem x) (:language hi)")

pool_path = tmp / "pool.jsonl"
rej_path = tmp / "rejected.jsonl"
proc = run("experiments.robot.libero.libero_para_cases", "import", "--para-dir", str(tmp / "para"),
           "--canonical-dir", str(CANON), "--output", str(pool_path), "--rejected", str(rej_path))
check("import exits 0", proc.returncode == 0, proc.stderr[-500:])
summary = json.loads(proc.stdout)
pool = load_results(pool_path)
rejected = load_results(rej_path)
check("accepted count", len(pool) == expected, f"{len(pool)} vs {expected}")
check("per-task counts", all(v == 60 for v in summary["per_task"].values()), summary["per_task"])
reasons = {Path(r["source_file"]).name: r["reason"] for r in rejected}
check("changed goal rejected", "changed_goal.bddl" in reasons, reasons)
check("changed init rejected with section", "changed_init.bddl" in reasons and ":init" in reasons["changed_init.bddl"],
      reasons.get("changed_init.bddl"))
check("malformed rejected", "broken.bddl" in reasons and "parse error" in reasons["broken.bddl"])
check("canonical copy skipped", summary["reasons"].get("canonical instruction (skipped)") == 1, summary["reasons"])
check("duplicate merged", summary["reasons"].get("duplicate paraphrase (merged)") == 1, summary["reasons"])
nested = [p for p in pool if "(carefully)" in p["instruction"]]
check("nested parentheses kept in language", len(nested) == 200, len(nested))
check("task mapping by sections", all(p["task_name"] in p["source_file"] for p in pool))
check("groups from directories", {p["para_group"] for p in pool} == {"bddl_files/" + g for g in groups})

# ---- split: state mode --------------------------------------------------------------------------------------------
out_state = tmp / "split_state"
proc = run("experiments.robot.libero.libero_para_cases", "split", "--pool", str(pool_path),
           "--output-dir", str(out_state), "--mode", "state", "--seed", "3")
check("state split exits 0", proc.returncode == 0, proc.stderr[-800:])
splits = {name: load_cases(out_state / f"{name}.jsonl") for name in ("train", "val", "test")}
check("state sizes", [len(splits[s]) for s in ("train", "val", "test")] == [30, 40, 120],
      [len(splits[s]) for s in ("train", "val", "test")])
paras = {s: {c["para_id"] for c in cs if c["category"] == "paraphrase"} for s, cs in splits.items()}
pairs = {s: {(c["task_id"], c["state_index"]) for c in cs} for s, cs in splits.items()}
check("paraphrases disjoint", not (paras["train"] & paras["val"] or paras["train"] & paras["test"]
                                   or paras["val"] & paras["test"]))
check("task/state disjoint", not (pairs["train"] & pairs["val"] or pairs["train"] & pairs["test"]
                                  or pairs["val"] & pairs["test"]))
check("no clean in train/val", all(c["category"] == "paraphrase" for s in ("train", "val") for c in splits[s]))
clean = [c for c in splits["test"] if c["category"] == "clean"]
check("clean test cases", len(clean) == 20 and all(c["instruction"] == lpc.LIBERO_GOAL_TASKS[c["task_id"]]
                                                   .replace("_", " ") for c in clean))
check("test states in range", all(25 <= c["state_index"] < 50 for c in splits["test"]))
test_states_per_task = {}
for c in splits["test"]:
    test_states_per_task.setdefault(c["task_id"], []).append(c["state_index"])
check("distinct test states within task", all(len(v) == len(set(v)) for v in test_states_per_task.values()))
group_cov = {s: {c["para_group"] for c in cs if c["category"] == "paraphrase"} for s, cs in splits.items()}
check("stratified: every split covers every group", all(g == {"bddl_files/" + x for x in groups} for g in group_cov.values()), group_cov)
proc2 = run("experiments.robot.libero.libero_para_cases", "split", "--pool", str(pool_path),
            "--output-dir", str(tmp / "split_state2"), "--mode", "state", "--seed", "3")
same = all((out_state / f).read_text() == (tmp / "split_state2" / f).read_text()
           for f in ("train.jsonl", "val.jsonl", "test.jsonl"))
check("split deterministic for a seed", same)
proc3 = run("experiments.robot.libero.libero_para_cases", "split", "--pool", str(pool_path),
            "--output-dir", str(out_state), "--mode", "state", expect_ok=False)
check("refuses to overwrite", proc3.returncode != 0 and "exists" in proc3.stderr)

# ---- split: task mode ---------------------------------------------------------------------------------------------
out_task = tmp / "split_task"
proc = run("experiments.robot.libero.libero_para_cases", "split", "--pool", str(pool_path),
           "--output-dir", str(out_task), "--mode", "task")
check("task split exits 0", proc.returncode == 0, proc.stderr[-800:])
tsplits = {name: load_cases(out_task / f"{name}.jsonl") for name in ("train", "val", "test")}
ttasks = {s: {c["task_id"] for c in cs} for s, cs in tsplits.items()}
check("task-mode tasks", ttasks == {"train": {0, 1, 2, 5}, "val": {6, 8}, "test": {3, 4, 7, 9}}, ttasks)
proc = run("experiments.robot.libero.libero_para_cases", "split", "--pool", str(pool_path),
           "--output-dir", str(tmp / "bad"), "--mode", "task", "--val-tasks", "0", expect_ok=False)
check("task-mode overlap rejected", proc.returncode != 0 and "disjoint" in proc.stderr)

# ---- summarize / audit --------------------------------------------------------------------------------------------
def fake_results(cases, rate_fn, rewriter):
    out = []
    for i, c in enumerate(cases):
        out.append({"case_id": c["case_id"], "status": "ok", "success": rate_fn(i, c),
                    "original_instruction": lpc.LIBERO_GOAL_TASKS[c["task_id"]].replace("_", " "),
                    "input_instruction": c["instruction"],
                    "rewritten_instruction": canonicalize_instruction(c["instruction"]),
                    "rewriter_raw_instruction": c["instruction"], "rewriter": rewriter})
    return out

from experiments.robot.libero.intervention_utils import write_jsonl  # noqa: E402
test_cases = splits["test"]
ident = tmp / "ident.jsonl"
evo = tmp / "evo.jsonl"
write_jsonl(ident, fake_results(test_cases, lambda i, c: c["category"] == "clean" or i % 3 == 0, "identity"))
write_jsonl(evo, fake_results(test_cases, lambda i, c: c["category"] == "clean" or i % 3 != 2, "openai"))
proc = run("experiments.robot.libero.libero_para_cases", "summarize", "--cases", str(out_state / "test.jsonl"),
           "--result", f"identity={ident}", "--result", f"evolved={evo}", "--output", str(tmp / "summary.json"))
check("summarize exits 0", proc.returncode == 0, proc.stderr[-500:])
print(proc.stdout)
summ = json.loads((tmp / "summary.json").read_text())
check("summary clean rate", summ["identity"]["groups"]["category=clean"]["rate"] == 1.0)
check("summary groups present", any(k.startswith("group=") for k in summ["evolved"]["groups"]))
log = tmp / "evals.jsonl"
with open(log, "w") as f:
    for rec in fake_results(splits["val"], lambda i, c: i % 2 == 0, "openai"):
        f.write(json.dumps({"candidate": "PROMPT A", "result": rec}) + "\n")
        f.write(json.dumps({"candidate": "PROMPT B", "result": rec}) + "\n")
(tmp / "prompt.txt").write_text("PROMPT A\n")
proc = run("experiments.robot.libero.libero_para_cases", "audit", "--logs", str(log), "--prompt",
           str(tmp / "prompt.txt"), "--output", str(tmp / "audit.tsv"))
rows = (tmp / "audit.tsv").read_text().strip().splitlines()
check("audit filters by prompt", proc.returncode == 0 and len(rows) == 1 + len(splits["val"]), len(rows))

# ---- worker protocol, hide_canonical, PromptBreeder fitness budget ------------------------------------------------
mock = tmp / "mock_worker.py"
mock.write_text(r'''
import json, sys
print("loading model...", flush=True)  # noise before results, like the real worker's stderr redirect
for line in sys.stdin:
    req = json.loads(line)
    case, cand = req["case"], req["candidate"]
    ok = ("canonical" in cand) == (case["state_index"] % 2 == 0)
    res = {"case_id": case["case_id"], "category": case["category"], "status": "ok", "success": ok,
           "steps": 120 if ok else 300, "original_instruction": "CANON", "input_instruction": case["instruction"],
           "rewritten_instruction": case["instruction"].lower()}
    print("INTERVENTION_RESULT " + json.dumps({"result": res}), flush=True)
''')
client = oi.WorkerClient([PY, str(mock)], str(tmp / "wlog.jsonl"), max_evals=5, hide_canonical=True)
try:
    score, fb = client.evaluate("prompt canonical", splits["train"][0])
    check("worker round trip", isinstance(score, float) and "success" in fb)
    check("hide_canonical drops answer key", "original_instruction" not in fb, fb)
    for c in splits["train"][1:5]:
        client.evaluate("p", c)
    try:
        client.evaluate("p", splits["train"][5])
        check("hard budget enforced", False)
    except RuntimeError as e:
        check("hard budget enforced", "budget" in str(e))
finally:
    client.close()
client = oi.WorkerClient([PY, str(mock)], str(tmp / "wlog2.jsonl"))
try:
    _, fb = client.evaluate("p", splits["train"][0])
    check("default keeps original_instruction", fb.get("original_instruction") == "CANON")
finally:
    client.close()

from experiments.robot.libero import optimize_promptbreeder as opb  # noqa: E402
client = oi.WorkerClient([PY, str(mock)], str(tmp / "wlog3.jsonl"))
try:
    fit = opb.Fitness(client, max_evals=8)
    s1 = fit.score("prompt canonical", splits["train"][:4])
    s2 = fit.score("prompt canonical", splits["train"][:4])
    check("PB fitness cached", fit.used == 4 and s1 == s2, fit.used)
    try:
        fit.score("other", splits["train"][:5])
        check("PB budget enforced", False)
    except RuntimeError:
        check("PB budget enforced", fit.used == 8, fit.used)
finally:
    client.close()


class A:  # minimal args namespace for worker_command
    worker_python = "/x/python"; suite = "libero_goal"; checkpoint = "ck"; env_seed = 0; policy_seed = 7
    num_open_loop_steps = 8; rewriter = "openai"; rewriter_base_url = "http://h/v1"; rewriter_postprocess = "canonical"
    rewriter_model = "m"; rewriter_command = None


cmd = oi.worker_command(A)
check("worker command carries postprocess", cmd[cmd.index("--rewriter-postprocess") + 1] == "canonical")
check("worker command carries model", cmd[cmd.index("--rewriter-model") + 1] == "m")

# supported_kwargs against a stand-in dataclass
import dataclasses  # noqa: E402


@dataclasses.dataclass
class FakeEngine:
    run_dir: str = ""
    cache_evaluation: bool = False


check("supported_kwargs keeps known", oi.supported_kwargs(FakeEngine, {"cache_evaluation": True}) == {
    "cache_evaluation": True})
check("supported_kwargs drops unknown", oi.supported_kwargs(FakeEngine, {"nope": 1}) == {})

# ---- GEPA CLI validation runs before the gepa import -------------------------------------------------------------
proc = run("experiments.robot.libero.optimize_interventions", "--worker-python", PY, "--train-cases",
           str(out_state / "train.jsonl"), "--val-cases", str(out_state / "val.jsonl"), "--output", str(tmp / "o.txt"),
           "--eval-log", str(tmp / "e.jsonl"), "--gepa-output-dir", str(tmp / "g"), "--reflection-model", "x",
           "--max-evals", "50", "--rewriter", "openai", "--rewriter-model", "m", expect_ok=False)
check("GEPA rejects budget smaller than margin+val", proc.returncode != 0 and "leaves" in proc.stderr,
      proc.stderr[-300:])
proc = run("experiments.robot.libero.optimize_interventions", "--worker-python", PY, "--train-cases",
           str(out_state / "train.jsonl"), "--val-cases", str(out_state / "val.jsonl"), "--output", str(tmp / "o.txt"),
           "--eval-log", str(tmp / "e.jsonl"), "--gepa-output-dir", str(tmp / "g"), "--reflection-model", "x",
           "--max-evals", "500", "--rewriter", "openai", "--rewriter-model", "m", "--rewriter-postprocess",
           "canonical", "--hide-canonical", "--reflection-minibatch-size", "6", expect_ok=False)
check("GEPA reaches gepa import with valid args", proc.returncode != 0 and "optimize_anything API is required"
      in proc.stderr, proc.stderr[-300:])

print()
print("FAILURES:", failures if failures else "none")
sys.exit(1 if failures else 0)
