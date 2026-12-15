"""Register a native first-word corpus, keeping the last text in each class separate."""

from argparse import ArgumentParser
from pathlib import Path

from align_native_pause_phones import pronunciation_dictionary
from audit_opening_breath import digest, read_pinned, write_json
from fit_opening_codes import tokenized

from training_suite.training.sophon_voice.latent_targets import read_panel


def register(lines, lexicon, excluded):
    rows, classes, first_words, scripts = [], set(), set(), set()
    for line in lines:
        phone, *texts = line.split("\t")
        if phone in classes or len(texts) != 5:
            raise ValueError("Need five texts in each unique sound class")
        classes.add(phone)
        for j, text in enumerate(texts):
            tokens = tokenized(text)
            if (
                not tokens
                or not all(lexicon.get(t) for t in tokens)
                or lexicon[tokens[0]][0] != phone
            ):
                raise ValueError(f"Missing or unexpected pronunciation for {text}")
            if tokens in scripts or tokens in excluded or tokens[0] in first_words:
                raise ValueError("Reused opening or overlapping text")
            first_words.add(tokens[0])
            scripts.add(tokens)
            rows.append(
                {
                    "id": f"start-{phone.lower()}-{j + 1}",
                    "language": "en",
                    "text": text,
                    "split": "train" if j < 4 else "holdout",
                    "phone": phone,
                }
            )
    if not rows:
        raise ValueError("No registered speech")
    return rows


def prepare(args):
    plan = read_pinned(args.parent, args.parent_sha256)
    old = read_pinned(args.exclude, plan["exclude"])
    text = {tokenized(t) for _, _, t in old}
    for section in ["panel", "train"]:
        group = plan[section]
        records = read_pinned(Path(group["path"]) / "summary.json", group["summary"])
        text.update(tokenized(r["tagged_text"]) for r in records["rows"])
    for item in read_pinned(args.endings, args.endings_sha256)["sources"]:
        rows = read_pinned(
            Path(item["stock"]) / "summary.json", item["summary_sha256"]
        )["rows"]
        text.update(tokenized(r["tagged_text"]) for r in rows)
    phones = read_pinned(args.phone_plan, args.phone_plan_sha256)
    dictionary = Path(phones["dictionary"])
    if digest(dictionary) != phones["dictionary_sha256"]:
        raise ValueError("Changed pronunciation dictionary")
    source = Path(__file__).with_name("first-sound-scripts.tsv")
    rows = register(
        source.read_text().splitlines(), pronunciation_dictionary(dictionary), text
    )
    panel = args.root / "panel.json"
    write_json(panel, [[r["id"], r["language"], r["text"]] for r in rows])
    pin = digest(panel)
    read_panel(panel, pin)
    write_json(
        args.root / "registration.json",
        {
            "scope": "Native Talker control recordings. Reserve the fifth sentence in each class for evaluation before any optimization.",
            "seed": plan["seed"],
            "parent_sha256": args.parent_sha256,
            "endings_sha256": args.endings_sha256,
            "phone_plan_sha256": args.phone_plan_sha256,
            "scripts_sha256": digest(source),
            "source_sha256": digest(Path(__file__)),
            "excluded_scripts": len(text),
            "panel_sha256": pin,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for s in ("root", "exclude", "parent", "phone-plan", "endings"):
        cli.add_argument("--" + s, type=Path, required=True)
        if s not in ("root", "exclude"):
            cli.add_argument("--" + s + "-sha256", required=True)
    prepare(cli.parse_args())
