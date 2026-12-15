"""Register an original-waveform conditioning fit using admitted human fitting pairs."""

from argparse import ArgumentParser
from pathlib import Path
import wave

import torch

from audit_opening_breath import digest, read_pinned
from register_esd_effort_expansion import reference_script_digests
from search_native_effort import BASELINE, PARAMETERS, checkpoint, read_asset, write_trial_plan


FRACTIONS = (("quarter", .25), ("half", .5), ("three-quarters", .75))


def duration(reference):
    path = Path(reference["file"])
    if digest(path) != reference["sha256"]:
        raise ValueError("The paired human fitting audio changed")
    with wave.open(str(path)) as stream:
        samples = stream.getnframes()
        if stream.getframerate() != 24_000 or samples < 1:
            raise ValueError("Human duration fitting requires nonempty 24 kHz PCM")
        return samples


def fitting_examples(paired, sources, closed):
    refs = {case["id"]: case for source in sources for case in source["cases"]}
    protected_readers = {case.get("actor", case.get("speaker")) for case in closed}
    protected_scripts = set(reference_script_digests(closed))
    identities = set()
    result = []
    for row in paired:
        ref = refs[row["native_reference"]]
        if (row["split"] != "train" or ref["split"] != "train" or row["actor"] in protected_readers
                or row["script_sha256"] in protected_scripts or row["case"] in identities
                or (row["actor"], row["script_sha256"]) != (ref["speaker"], ref["script_sha256"])):
            raise ValueError("Emitted effort fitting must use unique fitting-only readers and scripts")
        identities.add(row["case"])
        result.append((row, ref))
    return result


def prepare(registration, pin, out):
    inputs = read_pinned(registration, pin)
    prior = read_asset(inputs["prior_optimizer"])
    pairs = read_asset(inputs["fitting_pairs"])
    fitting_source = read_asset(inputs["expanded_source"])
    prior_expansion = read_asset(inputs["closed_optimizer"])
    acquired = prior["inputs"]
    audit = read_asset(acquired["audit"])
    warm = read_asset(acquired["guarded"])
    expanded = read_asset(inputs["expanded_fit"])
    if (prior.get("phase") != "optimizer-validation" or not pairs["rows"]
            or pairs["held_audio_accessed"] is not False
            or pairs["calibration_sha256"] != acquired["calibration"]["sha256"]
            or pairs["optimizer_registration_sha256"] != inputs["closed_optimizer"]["sha256"]
            or expanded["initial_fit_sha256"] != acquired["guarded"]["sha256"]
            or expanded["graded_latent_strengths"] != [.5, 1., 1.5]
            or expanded["audit_sha256"] != acquired["audit"]["sha256"]
            or expanded["styles"] != warm["styles"]):
        raise ValueError("Use the admitted fitting revision and two matched original conditioning checkpoints")
    independent = read_asset(acquired["hold"])
    closed = [*prior["cases"], *prior_expansion["cases"],
              *(row for cohort in independent["cohorts"].values() for row in cohort)]
    examples = fitting_examples(pairs["rows"], (read_asset(acquired["sources"]), fitting_source), closed)
    if {row["style"] for row, _ in examples} != set(warm["styles"]):
        raise ValueError("All registered affect directions need original paired fitting speech")
    original = checkpoint(Path(acquired["guarded"]["path"]), warm, audit)
    fitted = checkpoint(Path(inputs["expanded_fit"]["path"]), expanded, audit)
    bank = {BASELINE: tuple(original[name] for name in PARAMETERS)}
    bank.update({label: tuple(torch.lerp(original[name], fitted[name], weight) for name in PARAMETERS)
                 for label, weight in FRACTIONS})
    measured = []
    for row, ref in examples:
        neutral = duration(row["source"]["neutral"])
        affect = duration(row["source"][row["style"]])
        measured.append(({**row, "target_duration_ratio": affect / neutral}, ref))
    assets = {**acquired, **inputs, "fitting_registration": {"path": str(registration.resolve()), "sha256": pin}}
    write_trial_plan(out, assets, bank, warm["styles"], measured, 0,
                     review={"scope": "Original Talker waveform fitting with paired human duration protection",
                             "fitting_duration_guard": True,
                             "condition_mixture_fractions": {BASELINE: 0., **dict(FRACTIONS)}})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.registration, args.registration_sha256, args.out)
