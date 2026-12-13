"""Materialize a registered uniform strength of word-local native frame changes."""

from argparse import ArgumentParser
from pathlib import Path
import shutil

from safetensors.torch import load_file, save_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from score_contextual_shared_eval import pinned


def materialize(run, output, percent):
    plan = pinned(run / "plan.json", run / "input-pins.sha256")
    fit_path = run / "fit" / "summary.json"
    fitted = pinned(fit_path, run / "results.sha256")
    comparison = pinned(run / "comparison.json", run / "comparison.sha256")
    if (not comparison["checks"]["improved_complete_pairs"] or comparison["admitted"]
            or comparison["fit_sha256"] != digest(fit_path)
            or [row["id"] for row in fitted["rows"]] != plan["planned_recordings"]
            or any(fitted[key] != value for key, value in plan.items())):
        raise ValueError("Strength comparison requires a verified fit with pronunciation gains and a retention miss")
    archive = Path(plan["selection_path"]).parent / "latent"
    read_pinned(archive / "source.json", plan["native_source_sha256"])
    stock = read_pinned(archive / "summary.json", plan["native_summary_sha256"])
    stock_rows = {row["id"]: row for row in stock["rows"]}
    output.mkdir(mode=0o700)
    shutil.copyfile(run / "plan.json", output / "plan.json")
    derived = output / "fit"
    derived.mkdir(mode=0o700)
    rows = []
    for row in fitted["rows"]:
        key = row["id"]
        item = row["arms"]["word-local"]
        original = archive / f"{key}.safetensors"
        filename = f"{key}-word-local.safetensors"
        source = fit_path.parent / filename
        baseline = stock_rows[key]
        if (filename != item["file"] or digest(source) != item["sha256"]
                or digest(original) != baseline["latent_sha256"]):
            raise ValueError(f"Stock or edited frames changed for {key}")
        anchor = load_file(original)["frames"].float()
        result = load_file(source)["frames"].float()
        if (list(anchor.shape) != baseline["latent_shape"] or result.shape != anchor.shape
                or item["frames"] != len(anchor) or not torch.isfinite(result).all()):
            raise ValueError(f"Original frame grid changed for {key}")
        scaled = torch.lerp(anchor, result, percent / 100).contiguous()
        if not torch.equal(scaled[anchor == result], anchor[anchor == result]):
            raise ValueError(f"Scaling altered an unchanged value for {key}")
        path = derived / filename
        save_file({"frames": scaled}, path)
        rows.append({"id": key, "arms": {"word-local": {
            "file": filename, "sha256": digest(path), "frames": len(scaled),
        }}})
    write_json(derived / "summary.json", {
        **plan, "strength_percent": percent, "source_fit_sha256": digest(fit_path),
        "source_comparison_sha256": digest(run / "comparison.json"), "rows": rows,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--percent", required=True, type=int, choices=range(1, 100), metavar="1..99")
    args = parser.parse_args()
    materialize(args.run.resolve(), args.output.resolve(), args.percent)
