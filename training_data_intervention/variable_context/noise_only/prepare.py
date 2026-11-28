"""Build neutral notes with measured prompt lengths for context augmentation."""

import argparse
from pathlib import Path

from feedback_intervention.common import ROOT, digest, freeze, read_json
from feedback_intervention.evaluate import policy_prompt, separated_context_prompt, token_count, with_context


NEUTRAL_SENTENCES = (
    "The archive uses a monthly naming convention.",
    "A reference number appears on the record.",
    "The document has a revision date.",
    "Entries are grouped by calendar month.",
    "The catalog includes a short index.",
    "The report is available in plain text.",
    "A column lists the publication year.",
    "The summary appears in the weekly bulletin.",
    "This entry belongs to a numbered series.",
    "The record includes a page count.",
    "Topics are listed in alphabetical order.",
    "The archive stores a copy of the publication.",
)


def prefix_prompt(instruction, note):
    question = policy_prompt(instruction).removeprefix("In: ")
    return f"In: context: {note.lower()}\n{question}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    config = read_json(ROOT / "configs/stage_b_full_warmup.json")
    checkpoint, revision = config["pretrained_checkpoint"], config["checkpoint_revision"]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision)
    calibration_task = "put the cream cheese in the bowl"
    clean_tokens = token_count(tokenizer, calibration_task)
    notes = []
    for count in (1, 2, 4, 7):
        for start in range(len(NEUTRAL_SENTENCES)):
            sentences = [NEUTRAL_SENTENCES[(start + offset) % len(NEUTRAL_SENTENCES)] for offset in range(count)]
            note = " ".join(sentences)
            prefix_tokens = len(tokenizer(prefix_prompt(calibration_task, note)).input_ids)
            suffix_tokens = token_count(tokenizer, with_context(calibration_task, note), separated_context_prompt)
            notes.append({"text": note, "sentences": count,
                          "added_tokens": {"prefix": prefix_tokens - clean_tokens,
                                           "suffix": suffix_tokens - clean_tokens}})
    freeze(args.output, {
        "checkpoint": checkpoint, "revision": revision, "generator_sha256": digest(__file__),
        "calibration_task": calibration_task, "remaining_training_input": "clean instruction", "notes": notes,
    })
    for position in ("prefix", "suffix"):
        sizes = [note["added_tokens"][position] for note in notes]
        print(f"{position}: {len(notes)} notes, {min(sizes)}–{max(sizes)} extra tokens", flush=True)


if __name__ == "__main__":
    main()
