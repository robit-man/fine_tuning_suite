"""Extend the registered affect optimizer with recovered fitting-only targets."""

from argparse import ArgumentParser, Namespace
from collections import Counter
import os
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from prepare_expanded_esd_effort_targets import sealed
from register_native_lexical_replay import register


def assemble(previous, expanded, anchors, out, previous_pin, new_pin, anchor_pin, hold, hold_pin):
    old = sealed(previous, "assembly.sha256", previous_pin)
    new = sealed(expanded / "recovery", "recovery-evidence.sha256", new_pin)
    aligned = sealed(expanded, "alignment-evidence.sha256", new[expanded / "alignment-evidence.sha256"])
    native = sealed(anchors, "anchor-evidence.sha256", anchor_pin)
    render = sealed(anchors, "render-evidence.sha256", native[anchors / "render-evidence.sha256"])
    plan = sealed(anchors, "execution-plan.sha256", render[anchors / "execution-plan.sha256"])
    binding = read_pinned(anchors / "anchor-binding.json", plan[anchors / "anchor-binding.json"])
    fresh_hold = read_pinned(hold, hold_pin)
    if (binding["optimizer_registration_sha256"] != hold_pin or fresh_hold["held_audio_accessed"] is not False
            or fresh_hold["training_takes"] != 0):
        raise ValueError("The independent optimizer registration must stay sealed")

    registry_path = previous / "registration.json"
    registry = read_pinned(registry_path, old[registry_path])
    old_targets, new_targets = previous / "targets/summary.json", expanded / "recovery/fit/summary.json"
    old_clock, new_clock = previous / "word-clock.json", expanded / "alignment/word-clock.json"
    prior = read_pinned(old_targets, old[old_targets])
    recovered = read_pinned(new_targets, new[new_targets])
    prior_timing = read_pinned(old_clock, old[old_clock])
    fresh_timing = read_pinned(new_clock, aligned[new_clock])
    if (prior["word_clock_sha256"] != registry["word_clock_sha256"] or prior["word_clock_sha256"] != old[old_clock]
            or prior["pairs_sha256"] != registry["pairs_sha256"]
            or recovered["word_clock_sha256"] != aligned[new_clock]
            or recovered["pairs_sha256"] != aligned[expanded / "alignment/pairs.json"]
            or recovered["audit_sha256"] != prior["audit_sha256"]):
        raise ValueError("The two target archives must bind the same original model and their own word clocks")
    receipts = {row["id"]: row for row in fresh_timing["rows"]}
    exact_references = {row["id"] for row in
                        read_pinned(anchors / "anchor-admission.json", native[anchors / "anchor-admission.json"])["rows"]
                        if row["exact_both"]}
    prior_ids = {row["pair"]["id"] for row in prior["rows"]}
    if (set(receipts) != {row["pair"]["id"] for row in recovered["rows"]}
            or prior_ids != set(registry["links"]) or recovered["completed"] != len(receipts)
            or len(fresh_timing["rows"]) != len(receipts) or prior["completed"] != len(prior_ids)
            or prior_ids & set(receipts)):
        raise ValueError("The two optimizer archives must be complete and disjoint")
    links, groups = registry["links"], registry["groups"]
    protected = {value["text_sha256"] for value in links.values()} | {row["script_sha256"] for row in fresh_hold["cases"]}
    fitting_readers = {links[key]["speaker"] for key in groups["train"]}
    reserved_readers = {links[key]["speaker"] for key in groups["validation"]} | set(fresh_hold["readers"])
    styles = {row["style"] for row in links.values()}
    for row in recovered["rows"]:
        pair = row["pair"]
        key = pair["id"]
        receipt = receipts[key]
        reference = Path(pair["native_latent_file"]).stem
        reader, script, style = (receipt[field] for field in ("speaker", "script_sha256", "style"))
        if (reader != pair["speaker"] or reader not in fitting_readers or reader in reserved_readers
                or script in protected or binding["scripts"].get(reference) != script or style not in styles
                or reference not in exact_references or receipt["status"] != "screened"
                or pair["text_alignment"]["training_target_clock"] != "word-anchored"):
            raise ValueError(f"A new optimizer target escaped its fitting-audio or word admission: {key}")
        links[key] = {"style": style, "speaker": reader, "speaker_id": reader, "text_sha256": script,
                      "split": "train", "native_reference": reference}
        groups["train"].append(key)
    if {links[key]["style"] for key in receipts} != styles:
        raise ValueError("The expanded set must cover every existing direction")

    out.mkdir(mode=0o700)
    targets = out / "targets"
    targets.mkdir()
    for data, original in ((prior, old_targets.parent), (recovered, new_targets.parent)):
        for row in data["rows"]:
            filename = row["fitted_file"]
            if filename != f'{row["pair"]["id"]}.safetensors' or digest(original / filename) != row["fitted_sha256"]:
                raise ValueError(f"Changed recovered target {filename}")
            os.link(original / filename, targets / filename)
    rows = prior["rows"] + recovered["rows"]
    write_json(out / "pairs.json", [row["pair"] for row in rows])
    pairs_pin = digest(out / "pairs.json")
    write_json(out / "word-clock.json", {"pairs_sha256": pairs_pin, "rows": prior_timing["rows"] + fresh_timing["rows"]})
    clock_pin = digest(out / "word-clock.json")
    target_path = targets / "summary.json"
    write_json(target_path, {"audit_sha256": prior["audit_sha256"], "pairs_sha256": pairs_pin,
                             "word_clock_sha256": clock_pin, "completed": len(rows), "rows": rows})
    old_stock, old_ctc = previous / "stock.json", previous / "aligned.json"
    old_replay = read_pinned(previous / "lexical-replay.json", old[previous / "lexical-replay.json"])
    stock = read_pinned(old_stock, old_replay["stock_sha256"])["rows"]
    ctc = read_pinned(old_ctc, old_replay["aligned_sha256"])["rows"]
    capture_path, ctc_path = anchors / "render/summary.json", anchors / "ctc/summary.json"
    added = {links[key]["native_reference"] for key in receipts}
    stock += [row for row in read_pinned(capture_path, render[capture_path])["rows"] if row["id"] in added]
    ctc += [row for row in read_pinned(ctc_path, native[ctc_path])["rows"] if row["parent"] in added]
    stock_path, ctc_output = out / "stock.json", out / "aligned.json"
    write_json(stock_path, {"completed": len(stock), "replay_exact": len(stock), "rows": stock})
    write_json(ctc_output, {"rows": ctc})
    replay = register(Namespace(stock=stock_path, stock_sha256=digest(stock_path), aligned=ctc_output,
                                aligned_sha256=digest(ctc_output), targets=target_path, targets_sha256=digest(target_path)))
    write_json(out / "lexical-replay.json", replay)
    write_json(out / "registration.json", {
        "groups": groups, "links": links, "pairs_sha256": pairs_pin, "word_clock_sha256": clock_pin,
        "input_evidence": {str(old_targets): old[old_targets], str(new_targets): new[new_targets]},
        "fresh_optimizer_registration_sha256": hold_pin, "fresh_optimizer_audio_opened": False,
    })
    write_json(out / "preflight.json", {
        "training": len(groups["train"]), "validation": len(groups["validation"]), "new_training": len(receipts),
        "new_by_style": dict(Counter(links[key]["style"] for key in receipts)), "anchors": replay["reference_count"],
        "fresh_optimizer_audio_opened": False, "fresh_optimizer_registration_sha256": hold_pin,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("previous", "expanded", "anchors", "out", "hold"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("previous-pin", "new-pin", "anchor-pin", "hold-pin"):
        parser.add_argument(f"--{name}", required=True)
    assemble(**vars(parser.parse_args()))
