"""Check the split, treatment inputs, rollout pairing, and multimodal request contract."""

import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from feedback_intervention.common import ROOT, freeze
from feedback_intervention.cases import PRIOR_PARA_PAIRS, build_cases
from feedback_intervention.evaluate import (
    comparisons, neutral_context, policy_prompt, processor_for_prompt, separated_context_prompt,
    stage_index, with_context,
)
from feedback_intervention.gemma import chat, warmup_packet
from feedback_intervention.lessons.run import lesson_schema, valid_lesson
from feedback_intervention.lessons.verify_images import probe_answer, score
from feedback_intervention.workflow.run import parse_steps


class ProtocolTest(unittest.TestCase):
    def test_context_formatter_moves_question_mark_and_preserves_the_rest(self):
        instruction = "Open the top drawer"
        command = with_context(instruction, "This note accompanies the current trial.")
        original = policy_prompt(command)
        updated = separated_context_prompt(command)
        self.assertEqual(updated, "In: What action should the robot take to open the top drawer?\n"
                                 "context: this note accompanies the current trial.\nOut:")
        self.assertEqual(original.replace("?", "", 1), updated.replace("?", "", 1))
        self.assertEqual(separated_context_prompt(instruction), policy_prompt(instruction))
        image = object()
        delegate = lambda text, received_image: (text, received_image)
        self.assertEqual(processor_for_prompt(delegate, command, updated)(original, image), (updated, image))
        with self.assertRaises(ValueError):
            processor_for_prompt(delegate, command, updated)("unexpected", image)

    def test_lesson_schema_and_validator_use_only_warmup_ids(self):
        allowed = {"task_00_state_03", "task_00_state_07"}
        schema = lesson_schema(allowed)
        self.assertEqual(schema["properties"]["evidence_ids"]["items"]["enum"], sorted(allowed))
        reply = {"lesson": "Grip the handle before pulling.", "reason": "Both pulls stalled.",
                 "evidence_ids": ["task_00_state_03"]}
        self.assertEqual(valid_lesson(reply, allowed, short=True), reply["lesson"])
        with self.assertRaises(ValueError):
            valid_lesson({**reply, "evidence_ids": ["task_00_state_20"]}, allowed, short=True)

    def test_case_manifests_exclude_development_para_text(self):
        metadata = ROOT / "external/LIBERO-Para/metrics/libero_para_metadata.csv"
        prior = PRIOR_PARA_PAIRS
        if not all(path.exists() for path in (metadata, prior)):
            self.skipTest("Benchmark assets and prior pilot are required.")
        development = build_cases("development", "para", metadata, prior)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "development.json"
            freeze(path, development)
            final = build_cases("final", "para", metadata, prior, path)
        text_keys = lambda document: {(row["task_id"], row["instruction"].casefold())
                                      for row in document["cases"]}
        self.assertEqual(len(final["cases"]), 90)
        self.assertTrue(text_keys(development).isdisjoint(text_keys(final)))

    def test_multimodal_request_sends_image_bytes_instead_of_path(self):
        response = {"choices": [{"message": {"content": '{"lesson":"Test"}'}, "finish_reason": "stop"}]}
        with tempfile.TemporaryDirectory() as temp, patch(
            "feedback_intervention.gemma.urllib.request.urlopen",
            return_value=io.BytesIO(json.dumps(response).encode()),
        ) as request:
            image = Path(temp) / "fixture.png"
            image_bytes = b"image payload fixture"
            image.write_bytes(image_bytes)
            schema = {"type": "object"}
            result, audit = chat("http://127.0.0.1:8000/v1", "System", "Evidence", [image], schema=schema)
        body = json.loads(request.call_args.args[0].data)
        image_part, text_part = body["messages"][1]["content"]
        self.assertEqual(base64.b64decode(image_part["image_url"]["url"].split(",")[1]), image_bytes)
        self.assertEqual(text_part["text"], "Evidence")
        self.assertEqual(body["response_format"]["json_schema"]["schema"], schema)
        self.assertEqual(result["lesson"], "Test")
        self.assertEqual(len(audit["image_sha256"]), 1)

    def test_bad_probe_json_is_saved_as_invalid_and_separate_from_abstention(self):
        response = {"choices": [{"message": {"content": "I cannot tell."}, "finish_reason": "stop"}]}
        with tempfile.TemporaryDirectory() as temp, patch(
            "feedback_intervention.gemma.urllib.request.urlopen",
            return_value=io.BytesIO(json.dumps(response).encode()),
        ) as request:
            path = Path(temp) / "answer.json"
            args = ("http://127.0.0.1:8000/v1", path, "episode", "text", "Is it open?", {"open": False}, [])
            row = probe_answer(*args)
            self.assertEqual(json.loads(path.read_text()), row)
            self.assertEqual(probe_answer(*args), row)
            self.assertEqual(request.call_count, 1)
        self.assertEqual(row["audit"]["raw_response"], "I cannot tell.")
        self.assertEqual(score([row])["text"], {
            "questions": 1, "invalid_responses": 1, "answered": 0, "correct": 0,
        })

    def test_packet_contains_warmup_comparisons_but_omits_full_goal(self):
        records = [
            {"id": str(i), "task_id": 3, "task_instruction": "Complete the original goal",
             "outcome": "policy_failure" if i == 0 else "success",
             "checks": {"drawer": False}, "trajectory_summary": []}
            for i in range(4)
        ]
        task, failures, packet = warmup_packet(records, 3)
        self.assertEqual(len(failures), 1)
        self.assertEqual(len(packet["successful_examples"]), 2)
        self.assertNotIn(task, json.dumps(packet))

    def test_workflow_keeps_one_fixed_total_budget(self):
        self.assertEqual([stage_index(step, 3, 300) for step in (0, 99, 100, 199, 200, 299)],
                         [0, 0, 1, 1, 2, 2])
        self.assertEqual(parse_steps({"steps": ["Open the drawer"]}), ["Open the drawer"])
        with self.assertRaises(ValueError):
            parse_steps({"steps": ["a", "b", "c", "d"]})

    def test_recoveries_and_regressions_require_matching_initial_images(self):
        a = {"id": "a", "condition": "baseline", "success": False, "initial_image_sha256": "0"}
        b = {**a, "condition": "lesson", "success": True}
        self.assertEqual(comparisons([a, b], [("baseline", "lesson")])["paired"]["lesson_vs_baseline"]
                         ["recovered"], 1)
        with self.assertRaises(ValueError):
            comparisons([a, {**b, "initial_image_sha256": "1"}], [("baseline", "lesson")])

    def test_neutral_prose_can_match_full_prompt_token_count(self):
        def words(text):
            return SimpleNamespace(input_ids=text.split())

        filler = neutral_context(words, "Open the middle drawer", "Reach for the handle first.")
        self.assertEqual(len(filler.split()), 5)
        self.assertNotIn("handle", filler)


if __name__ == "__main__":
    unittest.main()
