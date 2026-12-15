"""Compare the two fitted mel corrections without changing Talker frames or clocks."""

from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import fit_opening_acoustics as fit_module
import torch
from audit_opening_breath import digest, read_pinned, write_json
from fit_opening_acoustics import OpeningAcoustics, engine_for
from fit_opening_codes import reserve_device
from replay_opening_codes import initial_event
from safetensors.torch import load_file

from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


def corrected(engine, model, strength, protected):
    """Apply a single correction at the start of an unmarked, nonfinal stream."""

    class Render(engine.Render):
        def after_mel(self, mel, fin):
            if self.mel_cum is None and not fin and not protected:
                width = getattr(model, "prefix_frames", 2)
                self.original_start = mel[:, :, :width].clone()
                mel = model(mel, strength)
            return super().after_mel(mel, fin)

    return SimpleNamespace(Render=Render, ad_batch=engine.ad_batch, EN=engine.EN, e2b_all=engine.e2b_all)


def original_pitch_input(features, windows):
    """Redirect only the pitch input. Offsets count mel frames on the original clock."""
    if len(features) != len(windows):
        raise ValueError("Pitch and decoder batches differ")
    value = features.clone()
    for i, (renderer, offset, _) in enumerate(windows):
        original = getattr(renderer, "original_start", None)
        if original is None:
            continue
        width = original.shape[-1]
        if offset < 0 or width not in (2, 3) or original.shape != (1, features.shape[1], width):
            raise ValueError("Invalid native pitch window")
        if offset < width:
            value[i, :, : width - offset] = original[0, :, offset:]
    return value


def preserving_batch(native):
    """Mirror the released HiFT shape groups, including multi-block flushes."""

    def vocode(hift, windows):
        groups = {}
        for r, off, fin in windows:
            groups.setdefault((r.mel_cum.shape[2] - off, bool(fin)), []).append((r, off, fin))

        def restore(_module, args, kwargs):
            (features,) = args
            key = (features.shape[2], bool(kwargs.get("finalize", True)))
            group = groups.pop(key)
            return (original_pitch_input(features, group),), kwargs

        with hift.f0_predictor.register_forward_pre_hook(restore, with_kwargs=True):
            result = native(hift, windows)
        if groups:
            raise ValueError("Missing pitch window")
        return result

    return vocode


def render(core, engine, row, frames, *, trace=False, preserve=False):
    record = {}

    def pitch(_module, _args, result):
        if "initial_hz" not in record:
            record["initial_hz"] = result.flatten()[:4].float().tolist()

        if trace:
            fingerprints["pitch"].update(result.contiguous().cpu().numpy().tobytes())

    def excitation(_module, _args, result):
        fingerprints["source"].update(result[0].contiguous().cpu().numpy().tobytes())

    fingerprints = {"pitch": sha256(), "source": sha256()}
    with ExitStack() as stack:
        stack.enter_context(core.hift.f0_predictor.register_forward_hook(pitch))
        if trace:
            stack.enter_context(core.hift.m_source.register_forward_hook(excitation))
        pcm = replay_latents(
            core,
            engine,
            row["language"],
            frames,
            row["native_adapter_plans"],
            row["native_decoder_batches"],
            vocode=preserving_batch(engine.EN._hift_batch) if preserve else None,
        )
    if trace:
        for name, h in fingerprints.items():
            if h.digest() == sha256().digest():
                raise ValueError("Missing vocoder evidence")
            record[name + "_sha256"] = h.hexdigest()
    return pcm, record


@torch.no_grad()
def run(args):
    reserve_device(args.gpu, args.memory_mib)
    plan = read_pinned(args.plan, args.plan_sha256)
    fit = read_pinned(args.fit / "fit.json", args.fit_sha256)
    audit = read_pinned(args.audit, plan["audit"])
    full_path = plan["kind"] == "opening_path_v1"
    retention = full_path or plan["kind"] == "opening_retention_v1"
    distribution = retention or plan["kind"] == "opening_distribution_v1"
    rise = distribution or plan["kind"] == "opening_rise_v1"
    model_type = OpeningAcoustics
    trainer = Path(fit_module.__file__)
    if rise:
        from fit_opening_rise import OpeningRise

        model_type = OpeningRise
        trainer = trainer.with_name("fit_opening_rise.py")
        if distribution:
            from fit_opening_motion import checks

            trainer = trainer.with_name("fit_opening_distribution.py")
            stats = fit["stats"]["validation"]
            verified = checks(stats["stock"], stats["joint"])
            windows = 72
            if retention:
                from fit_onset_retention import checks as retention_checks

                trainer = trainer.with_name("fit_onset_retention.py")
                original = read_pinned(args.plan.with_name("distribution-plan.json"), plan["distribution_plan"])
                if original["code"] != digest(trainer.with_name("fit_opening_distribution.py")):
                    raise ValueError("Changed variation trainer")
                verified = retention_checks(stats)
                if full_path:
                    from fit_first_sounds import checks as path_checks

                    parent = read_pinned(args.plan.with_name("retention-plan.json"), plan["retention_plan"])
                    if parent["code"] != digest(trainer):
                        raise ValueError("Changed retention trainer")
                    trainer = trainer.with_name("fit_first_sounds.py")
                    corpus = plan["paths"]
                    labels = read_pinned(Path(corpus["root"]) / "clocks.json", corpus["clocks"])
                    ids = [r["id"] for r in labels["rows"] if r["split"] == "train" and not r["unusable"]]
                    if not ids or ids != fit["extra_ids"] or len(ids) != corpus["extra"]:
                        raise ValueError("Changed training cohort")
                    verified = path_checks(stats, bands="band_weight" in plan)
                    windows += len(ids)
                if fit["exact_decoder_calls"] != 2 * windows:
                    raise ValueError("Missing second-window verification")
            if (
                plan["motion_source"] != digest(trainer.with_name("fit_opening_motion.py"))
                or plan["code"] != digest(trainer)
                or fit["exact_start_windows"] != windows
                or verified != fit["checks"]["joint"]
                or not all(verified.values())
            ):
                raise ValueError("Unqualified opening distribution")
        if (
            not args.excitation_plan_sha256
            or plan["prefix_frames"] != model_type.prefix_frames
            or (not distribution and fit["decoder_code_sha256"] != digest(trainer.with_name("probe_startup_response.py")))
        ):
            raise ValueError("Unverified rise decoder or missing excitation control")
    if (
        fit["plan_sha256"] != args.plan_sha256
        or (not rise and plan["kind"] != "opening_acoustics_v1")
        or plan["primary"] != "joint"
        or fit["training_code_sha256"] != digest(trainer)
    ):
        raise ValueError("Changed source or fit")
    trace = args.excitation_plan_sha256 is not None
    if trace:
        protocol = read_pinned(args.plan.with_name("excitation-plan.json"), args.excitation_plan_sha256)
        if (
            protocol["mode"] != "original_excitation"
            or protocol["primary"] != plan["primary"]
            or protocol["fit_sha256"] != args.fit_sha256
            or protocol["plan_sha256"] != args.plan_sha256
            or protocol["preserve_after_ms"] != 500
            or (rise and protocol["previous_render_sha256"] != plan["parent_render"])
            or (distribution and (
                protocol["decoder_code_sha256"] != digest(trainer.with_name("probe_startup_response.py"))
                or protocol["architecture_sha256"] != digest(trainer.with_name("fit_opening_rise.py"))
            ))
        ):
            raise ValueError("Unregistered excitation comparison")
    models = {}
    for name in ("level", "joint"):
        path = args.fit / f"{name}.safetensors"
        if digest(path) != fit["weights"][name]:
            raise ValueError("Changed acoustic weights")
        model = model_type()
        model.load_state_dict(load_file(path))
        if not all(p.isfinite().all() for p in model.parameters()):
            raise ValueError("Invalid parameters")
        models[name] = model.eval().cuda()
    panel = plan["panel"]
    folder = Path(panel["path"])
    source = read_pinned(folder / "source.json", panel["source"])
    data = read_pinned(folder / "summary.json", panel["summary"])
    if (
        source["voice_sha256"] != audit["conditioning"]["sha256"]
        or source["upstream_commit"] != audit["source_revision"]
        or source["arm"] != "stock"
        or source["sample_rate_hz"] != 24000
        or source["decoder_steps"] != 2
        or not len(data["rows"]) == data["planned"] == data["replay_exact"]
        or plan["arms"] != ["stock", "zero", "level", "joint"]
    ):
        raise ValueError("Changed native controls")
    torch.manual_seed(plan["seed"])
    engine, core = engine_for(args, audit)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    rows = []
    for i, row in enumerate(data["rows"]):
        key = row["id"]
        path = folder / (key + ".safetensors")
        if (
            Path(key).name != key
            or not row["native_replay_exact"]
            or digest(path) != row["latent_sha256"]
            or row["waveform_sha256"] != row["replay_sha256"]
            or digest(folder / (key + ".wav")) != row["waveform_sha256"]
            or row["native_adapter_plans"][0] != [0, 3, 0, 2]
        ):
            raise ValueError("Invalid native adapter window or original audio")
        frames = load_file(path, device="cuda")["frames"]
        protected = initial_event(row["tagged_text"])
        outputs = {}
        for name in plan["arms"]:
            torch.manual_seed(plan["seed"])
            backend = engine
            if name != "stock":
                model = models["joint" if name == "zero" else name]
                backend = corrected(engine, model, float(name != "zero"), protected)
            pcm, evidence = render(core, backend, row, frames, trace=trace, preserve=trace and name != "stock")
            if name == "stock":
                control_pcm = pcm
                control = evidence
            if trace:
                if evidence != control:
                    raise ValueError(f"Pitch or excitation changed for {key} {name}")
                start = protocol["preserve_after_ms"] * 24 * 2
                evidence = {**evidence, "later_identical": len(pcm) > start and pcm[start:] == control_pcm[start:]}
            dest = args.out / f"{key}-{name}.wav"
            _wav(dest, pcm)
            checksum = digest(dest)
            if len(pcm) != 2 * row["replay_samples"] or (
                (name in ("stock", "zero") or protected) and checksum != row["replay_sha256"]
            ):
                raise ValueError(f"Clock or control mismatch for {key} {name}")
            outputs[name] = {"file": dest.name, "sha256": checksum, **evidence}
            print(f"{4 * i + len(outputs)}/{4 * len(data['rows'])} {key} {name}", flush=True)
        rows.append(
            {
                "id": key,
                "text": row["tagged_text"],
                "language": row["language"],
                "samples": row["replay_samples"],
                "width": 16,
                "stock_sha256": row["waveform_sha256"],
                "protected": protected,
                "arms": outputs,
            }
        )
    write_json(
        args.out / "renders.json",
        {
            "rows": rows,
            **({"excitation_plan_sha256": args.excitation_plan_sha256} if trace else {}),
            "arms": plan["arms"],
            "plan_sha256": args.plan_sha256,
            "fit_sha256": args.fit_sha256,
            "replay_sha256": digest(Path(__file__)),
            "voice_sha256": source["voice_sha256"],
            "scope": "Stored native Talker frames through the original KV decoder and scheduled HiFT. Same voice and seed.",
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for field in ("audit", "model", "plan", "fit", "upstream", "out"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--excitation-plan-sha256")
    cli.add_argument("--gpu", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--fit-sha256", required=True)
    run(cli.parse_args())
