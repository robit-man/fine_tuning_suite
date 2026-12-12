"""Fit a fixed-text pitch support predictor from original Talker text memory."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from safetensors import safe_open
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from tokenizers import Tokenizer

from audit_opening_breath import ENGLISH_WORD, digest, read_pinned, write_json
from hift_reference_oracle import verify
from prepare_delivery_word_pitch import index
from register_native_word_control import JUNK


MODES = ("style", "text_memory")
COMPONENTS = 12
STYLE_REGULARIZATION = .25
NEGATIVE_QUANTILE = .90


def native_word_tokens(tokenizer, capture):
    source = JUNK.sub("", capture["tagged_text"]).strip()
    clock = capture["text_alignment"]
    encoded = tokenizer.encode(source, add_special_tokens=False)
    if clock["text_context_length"] or [*encoded.ids, tokenizer.token_to_id("<|im_end|>")] != clock["token_ids"]:
        return None
    lexical = list(ENGLISH_WORD.finditer(source.lower().replace("’", "'")))
    mapping = []
    for word in lexical:
        tokens = [i for i, (start, end) in enumerate(encoded.offsets) if start < word.end() and word.start() < end]
        mapping.append(tokens)
    return [word.group() for word in lexical], mapping


def read_examples(args, plan, support):
    verify(args.tokenizer, args.tokenizer_sha256)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    stock = read_pinned(args.stock, plan["sources"]["stock"])
    captures = index(stock["rows"], "id")
    checked, excluded = {}, Counter()
    rows, memories = [], []
    for key, example in plan["examples"].items():
        local = support["examples"][key]
        name = example["trajectory"]
        if (local["cohort"], local["trajectory"], local["style"]) != (example["cohort"], name, example["style"]):
            raise ValueError(f"eligibility labels changed cohort, trajectory or style: {key}")
        if name not in checked:
            token_map = native_word_tokens(tokenizer, captures[name])
            if token_map is None:
                checked[name] = None
            else:
                native = plan["trajectories"][name]
                path = Path(native["path"])
                if native["latent_sha256"] != captures[name]["latent_sha256"]:
                    raise ValueError(f"native memory differs from original data: {name}")
                verify(path, native["latent_sha256"])
                with safe_open(path, framework="pt", device="cpu") as archive:
                    memory = archive.get_tensor("text_memory").float().numpy()
                if len(memory) != len(captures[name]["text_alignment"]["token_ids"]) or not np.isfinite(memory).all():
                    raise ValueError(f"invalid native token memory: {name}")
                checked[name] = (*token_map, memory)
        entry = checked[name]
        if entry is None:
            excluded[example["cohort"], "native_tokens"] += len(example["contexts"])
            continue
        lexical, spans, memory = entry
        sharing = Counter(token for span in spans for token in span)
        for position, context in example["contexts"].items():
            i = int(position)
            if not 1 <= i < len(lexical) - 1 or lexical[i - 1:i + 2] != context["words"]:
                raise ValueError(f"token memory no longer describes the registered neighborhood: {key}/{position}")
            if not spans[i] or any(sharing[token] > 1 for token in spans[i]):
                excluded[example["cohort"], "unmapped_or_shared_tokens"] += 1
                continue
            memories.append(memory[spans[i]].mean(0))
            rows.append({"case": key, "word_index": i, "cohort": example["cohort"], "style": example["style"],
                         "script_sha256": example["script_sha256"], "status": local["contexts"][position]["status"]})
    return rows, np.stack(memories), excluded


def fit_model(style, memory, labels, indices, *, with_memory):
    pca = None
    if with_memory:
        pca = PCA(n_components=COMPONENTS, svd_solver="randomized", whiten=True, random_state=20261211)
        pca.fit(memory[indices])
    features = np.c_[style, pca.transform(memory)] if pca is not None else style
    model = LogisticRegression(C=STYLE_REGULARIZATION, max_iter=200).fit(features[indices], labels[indices])
    return model.predict_proba(features)[:, 1], model, pca


def metrics(rows, scores, threshold):
    actual = np.array([row["status"] == "available" for row in rows])
    predicted = scores > threshold
    return {"contexts": len(rows), "eligible": int(actual.sum()), "predicted": int(predicted.sum()),
            "eligible_selected": int((actual & predicted).sum()), "protected_selected": int((~actual & predicted).sum()),
            "selected_by_label": dict(Counter(row["status"] for row, chosen in zip(rows, predicted, strict=True) if chosen)),
            "roc_auc": float(roc_auc_score(actual, scores)), "average_precision": float(average_precision_score(actual, scores)),
            "brier": float(np.square(scores - actual).mean())}


def run(args):
    plan = read_pinned(args.trajectories, args.trajectories_sha256)
    support = read_pinned(args.support, args.support_sha256)
    if support["trajectories_sha256"] != args.trajectories_sha256:
        raise ValueError("pitch eligibility must use the original pinned support labels")
    rows, memory, excluded = read_examples(args, plan, support)
    counts = Counter(row["cohort"] for row in rows)
    for (cohort, _), count in excluded.items():
        counts[cohort] += count
    if counts != plan["contexts"]:
        raise ValueError("the text eligibility probe lost registered pitch contexts")
    styles = sorted({row["style"] for row in rows})
    labels = np.array([row["status"] == "available" for row in rows])
    style = np.array([[item == row["style"] for item in styles] for row in rows], dtype=np.float32)
    groups = np.array([row["script_sha256"] for row in rows])
    train = np.array([i for i, row in enumerate(rows) if row["cohort"] == "train"])
    validation = np.array([i for i, row in enumerate(rows) if row["cohort"] == "validation"])
    if set(groups[train]) & set(groups[validation]):
        raise ValueError("the reserved text eligibility cohort shares optimizer-training scripts")
    folds = list(GroupKFold(n_splits=4).split(train, labels[train], groups[train]))
    reports = {}
    for step, mode in enumerate(MODES, 1):
        with_memory = mode == "text_memory"
        held = np.empty(len(train))
        for fold_train, fold_check in folds:
            probabilities, _, _ = fit_model(style, memory, labels, train[fold_train], with_memory=with_memory)
            held[fold_check] = probabilities[train[fold_check]]
        threshold = float(np.quantile(held[~labels[train]], NEGATIVE_QUANTILE, method="higher"))
        final, model, pca = fit_model(style, memory, labels, train, with_memory=with_memory)
        reports[mode] = {"threshold": threshold, "training_oof": metrics([rows[i] for i in train], held, threshold),
                         "validation": metrics([rows[i] for i in validation], final[validation], threshold),
                         "coefficients": model.coef_[0].tolist(), "intercept": float(model.intercept_[0])}
        if pca is not None:
            reports[mode]["memory_projection"] = {"mean": pca.mean_.tolist(), "axes": pca.components_.tolist(),
                                                 "scale": np.sqrt(pca.explained_variance_).tolist()}
        for values, indices in ((held, train), (final[validation], validation)):
            for i, value in zip(indices, values, strict=True):
                rows[i].setdefault("scores", {})[mode] = float(value)
        print(f"progress {step}/{len(MODES)} {mode}", flush=True)
    write_json(args.out, {"scope": "Fixed-text eligibility on reserved optimizer scripts. Native pitch labels and saved text memory.",
                          "source_sha256": digest(Path(__file__)), "support_sha256": args.support_sha256,
                          "trajectories_sha256": args.trajectories_sha256, "tokenizer_sha256": args.tokenizer_sha256,
                          "styles": styles, "registered": plan["contexts"], "negative_score_quantile": NEGATIVE_QUANTILE,
                          "excluded": [{"cohort": cohort, "reason": reason, "count": value}
                                       for (cohort, reason), value in sorted(excluded.items())],
                          "reports": reports, "rows": rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("trajectories", "support", "stock", "tokenizer", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("trajectories", "support", "tokenizer"):
        cli.add_argument(f"--{name}-sha256", required=True)
    run(cli.parse_args())
