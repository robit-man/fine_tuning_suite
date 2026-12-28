"""Fit the CPU voice read selector using only the labeled training partition."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression

from sophon_harness.read_policy import features


def load_examples(path):
    label = None
    labels, utterances = [], []
    for line in path.read_text().splitlines():
        if line.startswith("["):
            label = line[1:-1]
        elif line:
            labels.append(label)
            utterances.append(line)
    return labels, utterances


def train(source, output):
    labels, examples = load_examples(source)
    counts = [features(text) for text in examples]
    vocabulary = Counter(token for row in counts for token in row)
    vectorizer = DictVectorizer()
    matrix = vectorizer.fit_transform([{key: n for key, n in row.items() if vocabulary[key] >= 2}
                                       for row in counts])
    transform = TfidfTransformer(sublinear_tf=True)
    x = transform.fit_transform(matrix)
    classifier = LogisticRegression(alpha=0.01, max_iter=600, tol=1e-9, random_state=0)
    classifier.fit(x, labels)
    model = {
        "labels": classifier.classes_.tolist(),
        "threshold": 0.95,
        "training_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "bias": classifier.intercept_.round(7).tolist(),
        "weights": {
            token: [round(float(transform.idf_[i]), 7), *classifier.coef_[:, i].round(7).tolist()]
            for token, i in sorted(vectorizer.vocabulary_.items())
        },
    }
    output.write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n")
    print("training examples", Counter(labels), "features", len(model["weights"]))
    print("training accuracy", classifier.score(x, labels), "policy", hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train(Path(__file__).with_name("training.txt"), args.output)
