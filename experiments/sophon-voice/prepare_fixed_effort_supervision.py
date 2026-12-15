"""Register matched human and native word timing for fixed-frame affect fitting."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, words, write_json
from capture_fixed_effort_mels import load_fit
from training_suite.training.sophon_voice.data import transcript_digest


def prepare(parent, anchors, evidence_pin, mel_pin, out):
    plan, source, takes, _ = load_fit(parent, anchors / "fit-evidence.json", evidence_pin)
    mels = read_pinned(anchors / "mels/summary.json", mel_pin)
    pair_asset = plan["inputs"]["fitting_pairs"]
    original = read_pinned(Path(pair_asset["path"]), pair_asset["sha256"])
    pairs = {row["case"]: row for row in original["rows"]}
    by_id = {row["id"]: row for row in mels["rows"]}
    if (original["held_audio_accessed"] is not False or mels["fit_evidence_sha256"] != evidence_pin
            or mels["voice_sha256"] != source["voice_sha256"] or len(by_id) != mels["anchors"]
            or pairs.keys() != {row["id"] for row in plan["cases"]}
            or by_id.keys() != {row["stock"] for row in plan["cases"]}):
        raise ValueError("Bind the complete fitting-only pairs and exact original neutral mels")
    evidence, review, registered = {}, [], []

    def admit(path, pin, text, speaker, role):
        key = (path, pin, tuple(words(text)), speaker, role)
        if key not in evidence:
            if digest(path) != pin:
                raise ValueError(f"The registered {role} waveform changed")
            label = f"{role}-{len(review):04d}"
            evidence[key] = label
            review.append({"parent": label, "annotation": text, "speaker": speaker, "review_stratum": role,
                           "playback": {"file": str(path), "sha256": pin}})
        return evidence[key]

    for case in plan["cases"]:
        name, style, anchor = case["id"], case["style"], case["stock"]
        pair, mel, take = pairs[name], by_id[anchor], takes[anchor]
        text = take["tagged_text"]
        if (pair["split"] != "train" or pair["style"] != style or pair["actor"] != case["actor"]
                or pair["script_sha256"] != case["script_sha256"] or transcript_digest(text) != case["script_sha256"]
                or name not in mel["paired_targets"] or mel["waveform_sha256"] != take["waveform_sha256"]
                or mel["latent_sha256"] != take["latent_sha256"]):
            raise ValueError(f"Matched fitting evidence changed for {name}")
        native = admit(parent / "plan/render" / f"{anchor}.wav", take["waveform_sha256"], text, "phosphor-default", "native")
        human = []
        for role, label in (("neutral", "neutral"), (style, "directed")):
            audio = pair["source"][role]
            human.append(admit(Path(audio["file"]), audio["sha256"], text, case["actor"], label))
        registered.append({"id": name, "style": style, "actor": case["actor"], "script_sha256": case["script_sha256"],
                           "anchor": anchor, "native": native, "neutral": human[0], "directed": human[1]})
    out.mkdir(mode=0o700)
    write_json(out / "ctc-input.json", {"review": review})
    write_json(out / "registration.json", {"fit_evidence_sha256": evidence_pin, "mel_summary_sha256": mel_pin,
                                           "ctc_input_sha256": digest(out / "ctc-input.json"), "pairs": registered,
                                           "voices": sorted({row["actor"] for row in registered}), "styles": plan["styles"]})
    print(f"Registered {len(registered)} fitting pairs and {len(review)} distinct word-clock inputs", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("parent", "anchors", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--evidence-sha256", required=True)
    parser.add_argument("--mel-sha256", required=True)
    args = parser.parse_args()
    prepare(args.parent.resolve(), args.anchors.resolve(), args.evidence_sha256, args.mel_sha256, args.out)


if __name__ == "__main__":
    main()
