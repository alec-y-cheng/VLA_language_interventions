"""Evaluate the original instruction with no appended context."""

import argparse

from feedback_intervention.evaluate import add_evaluation_args, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_evaluation_args(parser)
    args = parser.parse_args()
    evaluate(args, "baseline", lambda case, tokenizer: {"baseline": [case["instruction"]]})


if __name__ == "__main__":
    main()
