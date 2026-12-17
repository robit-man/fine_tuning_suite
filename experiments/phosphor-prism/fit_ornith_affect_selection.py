"""Align Ornith observable delivery selection using screened speech transcripts and typed action rehearsal."""
from argparse import ArgumentParser
import ast
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random

from prepare_ornith_speech_acts import hash_file
from prism_expression_fit_data import load_affect_selection_examples
from training_suite.datasets.ornith_native_targets import tokenize_assistant_target
from training_suite.sophon_affect import AFFECT_GUIDANCE, POINT_CUE_GUIDANCE, split_affect
from training_suite.sophon_speech import MARKUP, validate_speech_text


def constant(path, name):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"Missing pinned serving instruction {name}")


def pack(args):
    from transformers import AutoTokenizer
    from fit_ornith_speech_acts import read_rows

    examples = load_affect_selection_examples(args.receipt, args.evidence_sha256)
    if hash_file(args.catalog) != args.catalog_sha256:
        raise ValueError("Pinned native action catalog changed")
    catalog = json.loads(args.catalog.read_text())
    tools = [{"type": item["type"], "function": item["function"]} for item in catalog if item["shown_initially"]]
    if not tools:
        raise ValueError("No initial native tool schemas")
    rehearsal_manifest = args.rehearsal / "manifest.json"
    if hash_file(rehearsal_manifest) != args.rehearsal_sha256:
        raise ValueError("Pinned action rehearsal manifest changed")
    manifest = json.loads(rehearsal_manifest.read_text())
    if hash_file(args.snapshot / "chat_template.jinja") != manifest["template_sha256"]:
        raise ValueError("Action rehearsal native tokenizer differs from the current Ornith source")
    rehearsal = read_rows(args.rehearsal / "rehearsal-targets.jsonl", manifest["rehearsal"]["sha256"])
    contrasts = read_rows(args.rehearsal / "contrast-targets.jsonl", manifest["contrasts"]["sha256"])
    if not all(row["has_execution_receipt"] is False for row in rehearsal + contrasts):
        raise ValueError("Action retention targets must retain their original training provenance")
    ornith = args.harness / "sophon_harness/ornith.py"
    policy = args.harness / "sophon_harness/affect_policy.py"
    profile = args.harness / "ornith-profile.example.json"
    system = "\n\n".join((json.loads(profile.read_text())["system_prompt"], constant(ornith, "_VOICE_GUIDANCE"),
                         POINT_CUE_GUIDANCE, AFFECT_GUIDANCE, constant(policy, "DELIVERY_SELECTION_GUIDANCE"),
                         constant(ornith, "_ACTION_GUIDANCE")))
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    rows, metadata = [], {}
    for split, samples in examples.items():
        for sample in samples:
            expected, _ = split_affect(sample.response)
            variants = (True, False) if split == "train" else (True,)
            for visible in variants:
                name = sample.name + ("-tools" if visible else "-plain")
                messages = [{"role": "system", "content": system}, {"role": "user", "content": sample.request}]
                ids, start = tokenize_assistant_target(tokenizer, messages, {"role": "assistant", "content": sample.response},
                                                        tools=tools if visible else None)
                if tokenizer.eos_token_id not in ids[start:] or start >= len(ids):
                    raise ValueError("Native Ornith target has no complete assistant terminator")
                rows.append({"id": name, "group": sample.name, "split": split, "kind": "affect_selection",
                             "input_ids": ids, "assistant_target_start": start})
                metadata[name] = {"expected_affect": expected.as_dict() if expected else None, "task": sample.task,
                                  "spoken_reply": sample.verbatim, "request": sample.request,
                                  "recording_sha256": sample.input_sha256, "tools": visible}
    # Balanced control exposure by intent and grade; preserve every original native tool rehearsal row in its own pool.
    pools = defaultdict(list)
    for row in rows:
        if row["split"] == "train":
            affect = metadata[row["id"]]["expected_affect"]
            key = (affect["style"], affect["grade"]) if affect else ("neutral", "none")
            pools[key].append(row)
    rng = Random(args.seed)
    for pool in pools.values():
        rng.shuffle(pool)
    retention = [row for row in rehearsal if row["split"] == "train"]
    paired_actions = [row for row in contrasts if row["split"] == "train"]
    rng.shuffle(retention)
    rng.shuffle(paired_actions)
    schedule = []
    while any(pools.values()):
        for category in sorted(pools):
            if not pools[category]:
                continue
            target = pools[category].pop()
            index = len(schedule)
            schedule.append([target["id"], retention[index % len(retention)]["id"],
                             paired_actions[index % len(paired_actions)]["id"]])
    if args.updates:
        if args.updates < len(pools) or args.updates > len(schedule):
            raise ValueError(f"Trial must cover every style/grade and fit the full {len(schedule)}-update schedule")
        schedule = schedule[:args.updates]
    selected = {name for batch in schedule for name in batch}
    training = [row for row in rows + rehearsal + contrasts if row["id"] in selected]
    validation = [row for row in rows if row["split"] != "train"] + [row for row in contrasts if row["split"] == "validation"]
    if len({row["id"] for row in training + validation}) != len(training + validation):
        raise ValueError("Training or validation target identifier collided")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    plan = {"scope": "Native typed selection alignment on exact independently recognized caller words, with existing action and no-action rehearsal. "
                     "Spoken-path qualification remains separate.",
            "source_snapshot": str(args.snapshot), "template_sha256": manifest["template_sha256"],
            "evidence_sha256": args.evidence_sha256, "catalog_sha256": args.catalog_sha256,
            "rehearsal_sha256": args.rehearsal_sha256, "harness_source_sha256": {p.name: hash_file(p) for p in (ornith, policy, profile)},
            "seed": args.seed, "updates": schedule, "training": training, "validation": validation,
            "metadata": metadata, "max_tokens": max(len(row["input_ids"]) for row in training + validation)}
    path = args.out / "plan.json"
    path.write_text(json.dumps(plan, separators=(",", ":")) + "\n")
    print(json.dumps({"updates": len(schedule), "training_targets": len(training), "validation_targets": len(validation),
                      "max_tokens": plan["max_tokens"], "plan_sha256": hash_file(path)}), flush=True)


def fit(args):
    from fit_ornith_speech_acts import train

    plan_path = args.plan / "plan.json"
    if hash_file(plan_path) != args.plan_sha256:
        raise ValueError("Pinned affect alignment optimizer plan changed")
    plan = json.loads(plan_path.read_text())
    if args.snapshot.resolve() != Path(plan["source_snapshot"]).resolve() or hash_file(args.snapshot / "chat_template.jinja") != plan["template_sha256"]:
        raise ValueError("Native Ornith source or chat template changed")
    training = {row["id"]: row for row in plan["training"]}
    updates = [[training[name] for name in batch] for batch in plan["updates"]]
    validation = plan["validation"]
    args.out.mkdir(mode=0o700, parents=True, exist_ok=args.resume)
    contract = {"plan_sha256": args.plan_sha256, "learning_rate": args.learning_rate, "allocator_mib": args.allocator_mib}
    if args.host_frozen_layers:
        if not (args.offload_decision and args.offload_decision_sha256 and args.initial_adapter and args.initial_adapter_sha256):
            raise ValueError("Reduced-memory Ornith fitting requires the exact native offload qualification and initial adapter")
        evidence = json.loads(args.offload_decision.read_text())
        if (hash_file(args.offload_decision) != args.offload_decision_sha256 or evidence["plan_sha256"] != args.plan_sha256
                or evidence["host_frozen_layers"] != args.host_frozen_layers or not all(evidence["checks"].values())
                or evidence["longest_tokens"] != max(len(row["input_ids"]) for row in training.values())
                or evidence["initial_adapter_sha256"] != args.initial_adapter_sha256
                or hash_file(args.initial_adapter) != args.initial_adapter_sha256
                or args.allocator_mib < evidence["peak_reserved_mib"] + 500):
            raise ValueError("Frozen placement or original initialization differs from the actual equivalence trial")
        contract.update(host_frozen_layers=args.host_frozen_layers, offload_decision_sha256=args.offload_decision_sha256,
                        initial_adapter_sha256=args.initial_adapter_sha256)
    if args.defer_generation_eval:
        contract["generation_evaluation"] = "pending_frozen_native_generation"
    path = args.out / "recipe.json"
    if args.resume:
        if json.loads(path.read_text()) != contract:
            raise ValueError("Native affect alignment resume would change its plan")
    else:
        path.write_text(json.dumps(contract, indent=2) + "\n")

    args.report_validation = True
    assess = None if args.defer_generation_eval else lambda model, tokenizer, label: assess_held(model, tokenizer, label, plan, args.out)
    train(args, updates, validation, target_logits_only=True, assess=assess)


def assess_held(model, tokenizer, label, plan, output):
    import torch
    from training_suite.evals.transcription import word_error_rate

    with torch.inference_mode():
        path = output / f"affect-{label}.json"
        if path.exists():
            return
        results = []
        for row in plan["validation"]:
            if row["kind"] != "affect_selection" or row["split"] != "holdout":
                continue
            context = plan["metadata"][row["id"]]
            ids = torch.tensor([row["input_ids"][:row["assistant_target_start"]]], dtype=torch.long, device="cuda")
            generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), eos_token_id=tokenizer.eos_token_id,
                                       max_new_tokens=128, do_sample=False)[0, ids.shape[1]:].tolist()
            finished = bool(generated) and generated[-1] == tokenizer.eos_token_id
            raw = tokenizer.decode(generated[:-1] if finished else generated, skip_special_tokens=False).strip()
            valid, selected, plain = False, None, ""
            try:
                if finished:
                    validate_speech_text(raw)
                    control, plain = split_affect(raw)
                    selected = control.as_dict() if control else None
                    valid = bool(plain)
            except ValueError:
                pass
            results.append(dict(id=row["id"], expected_affect=context["expected_affect"], selected_affect=selected,
                                valid=valid, affect_exact=valid and selected == context["expected_affect"], response=raw,
                                fixed_word_wer=word_error_rate(context["spoken_reply"], MARKUP.sub("", plain).strip())
                                if context["task"] == "fixed_reading" and valid else None))
            print(f"{label} affect {len(results)} {row['id']} exact={results[-1]['affect_exact']}", flush=True)
        nonneutral = [row for row in results if row["expected_affect"] is not None]
        neutral = [row for row in results if row["expected_affect"] is None]
        path.write_text(json.dumps({"scope": "Typed native template frozen holdout generation. Actual deployed speech qualification remains separate.",
                                    "cases": len(results), "expressive_exact": sum(row["affect_exact"] for row in nonneutral),
                                    "expressive_cases": len(nonneutral), "neutral_exact": sum(row["affect_exact"] for row in neutral),
                                    "neutral_cases": len(neutral), "rows": results}, indent=2) + "\n")


def generate(args):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    from probe_ornith_lora import load_trainable

    plan_file = args.plan / "plan.json"
    if hash_file(plan_file) != args.plan_sha256:
        raise ValueError("Frozen typed affect evaluation plan changed")
    plan = json.loads(plan_file.read_text())
    if args.snapshot.resolve() != Path(plan["source_snapshot"]).resolve():
        raise ValueError("Frozen typed generation source checkpoint changed")
    fit = json.loads((args.fit / "summary.json").read_text())
    recipe = json.loads((args.fit / "recipe.json").read_text())
    adapter = args.fit / "adapter/adapter_model.safetensors"
    if fit["updates"] != len(plan["updates"]) or recipe["plan_sha256"] != args.plan_sha256:
        raise ValueError("Frozen typed generation requires the completed original fit")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    contract = {"plan_sha256": args.plan_sha256, "fit_summary_sha256": hash_file(args.fit / "summary.json"),
                "adapter_sha256": hash_file(adapter), "initial_adapter_sha256": args.initial_adapter_sha256}
    path = args.out / "recipe.json"
    if path.exists() and json.loads(path.read_text()) != contract:
        raise ValueError("Frozen typed generation resume changed the candidate")
    path.write_text(json.dumps(contract, indent=2) + "\n")
    _, tokenizer, model, _, _ = load_trainable(args.snapshot, allocator_mib=args.allocator_mib)
    if args.initial_adapter is not None:
        if hash_file(args.initial_adapter) != args.initial_adapter_sha256 or recipe.get("initial_adapter_sha256") != args.initial_adapter_sha256:
            raise ValueError("Reference generation initialization differs from the actual fit")
        initial = load_file(args.initial_adapter)
        set_peft_model_state_dict(model, initial)
        if not all(torch.equal(value, get_peft_model_state_dict(model)[name].detach().cpu()) for name, value in initial.items()):
            raise ValueError("Reference native adapter did not restore exact initial tensors")
    model.eval()
    (args.out / "resident").touch()
    assess_held(model, tokenizer, "reference", plan, args.out)
    candidate = load_file(adapter)
    set_peft_model_state_dict(model, candidate)
    actual = get_peft_model_state_dict(model)
    if candidate.keys() != actual.keys() or not all(torch.equal(value, actual[name].detach().cpu()) for name, value in candidate.items()):
        raise ValueError("Frozen typed generation did not load the exact completed adapter")
    assess_held(model, tokenizer, "candidate", plan, args.out)
    (args.out / "summary.json").write_text(json.dumps({**contract, "reference_sha256": hash_file(args.out / "affect-reference.json"),
          "candidate_sha256": hash_file(args.out / "affect-candidate.json"), "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()}, indent=2)+"\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "fit", "generate"))
    for name in ("receipt", "snapshot", "catalog", "rehearsal", "harness", "out", "plan", "fit", "offload-decision", "initial-adapter"):
        parser.add_argument("--" + name, type=Path)
    for name in ("evidence-sha256", "catalog-sha256", "rehearsal-sha256", "plan-sha256", "offload-decision-sha256", "initial-adapter-sha256"):
        parser.add_argument("--" + name)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--allocator-mib", type=int, default=30000)
    parser.add_argument("--host-frozen-layers", type=int, default=0)
    parser.add_argument("--defer-generation-eval", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.mode == "plan":
        pack(args)
    elif args.mode == "fit":
        fit(args)
    else:
        generate(args)
