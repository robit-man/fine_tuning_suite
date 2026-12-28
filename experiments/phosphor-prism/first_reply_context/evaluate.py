"""Compare the decision model with abstention on an independent split."""
import argparse
from collections import Counter
from pathlib import Path

from fit import load_examples
from sophon_harness.read_policy import policy, select_read


def evaluate(path):
    labels, texts = load_examples(path)
    model = policy()
    offered = set(model["labels"]) - {"none"}
    decisions = [select_read(text, offered) or "none" for text in texts]
    print("Actual, predicted, count")
    for pair, n in sorted(Counter(zip(labels, decisions)).items()):
        print(*pair, n)
    print("wrong reads", sum(x != y and y != "none" for x, y in zip(labels, decisions)))
    print("missed reads", sum(x != y and y == "none" for x, y in zip(labels, decisions)))
    return labels, texts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    evaluate(args.source)
