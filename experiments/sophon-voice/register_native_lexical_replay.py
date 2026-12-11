"""Bind original Talker code replay to independently located opening words."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import read_pinned, words, write_json
from prepare_talker_codec_alignment import emitted_codes


def register(args):
    stock = read_pinned(args.stock, args.stock_sha256)
    aligned = read_pinned(args.aligned, args.aligned_sha256)
    fit = read_pinned(args.targets, args.targets_sha256)
    by_id = {row["parent"]: row for row in aligned["rows"]}
    latents = {row["latent_sha256"]: row for row in stock["rows"]}
    if (len(by_id) != len(aligned["rows"]) or len(latents) != len(stock["rows"])
            or stock["completed"] != stock["replay_exact"] or fit["completed"] != len(fit["rows"])):
        raise ValueError("original Talker lexical replay needs complete unique archives")
    needed = {row["pair"]["native_latent_sha256"] for row in fit["rows"]}
    rows = {}
    for key in sorted(needed):
        row = latents[key]
        clock = by_id[row["id"]]
        if clock["hash"] != row["waveform_sha256"] or not row["native_replay_exact"]:
            raise ValueError("opening recognition differs from the registered original Talker waveform")
        codes = emitted_codes(row["latent_shape"][0])
        if codes <= 0 or codes * 960 != row["replay_samples"]:
            raise ValueError("opening recognition does not use the native emitted code clock")
        reference = words(row["tagged_text"])
        opening = clock["word_spans"][:1]
        prefix = 0
        if (reference and opening and opening[0]["word"] == reference[0]
                and opening[0]["posterior_mean"] >= .70 and 0 <= opening[0]["start_s"] < opening[0]["end_s"]):
            span = opening[0]
            prefix = min(codes, max(1, round(span["end_s"] * 25)))
        rows[key] = {"id": row["id"], "code_count": codes, "opening_code_count": prefix,
                     "waveform_sha256": row["waveform_sha256"]}
    return {"scope": "Original Talker lexical replay on the registered optimizer prompts",
            "stock_sha256": args.stock_sha256, "aligned_sha256": args.aligned_sha256,
            "targets_sha256": args.targets_sha256, "reference_count": len(rows),
            "located_openings": sum(row["opening_code_count"] > 0 for row in rows.values()), "rows": rows}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("stock", "aligned", "targets"):
        cli.add_argument(f"--{name}", required=True, type=Path)
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    write_json(args.out, register(args))
