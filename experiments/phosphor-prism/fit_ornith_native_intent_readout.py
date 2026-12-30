"""Fit the last native attention block for a one-token effect decision."""
import json
from pathlib import Path
import random
import re
import sys
import time
import torch
from torch.nn.functional import cross_entropy

from probe_ornith_lora import load_trainable

root, snapshot, fit = map(Path, sys.argv[1:])
fit.mkdir(mode=0o700)
sources = [
    root / "ornith_speech_act_contrasts.json",
    root / "ornith_fresh_receipt_contrasts.json",
    root / "ornith_intent_preference_contrasts.json",
]
partitions = {"train": [], "validation": []}
seen = {}
for source in sources:
    for row in json.loads(source.read_text()):
        split = row["split"]
        prompts = tuple(re.sub(r"\W+", " ", row[k].casefold()).strip() for k in ("non_action", "action"))
        if any(p in seen for p in prompts):
            if any(seen.get(p, split) != split for p in prompts):
                raise ValueError("A request occurs in both partitions")
            continue
        seen.update(dict.fromkeys(prompts, split))
        partitions[split].append((row["group"], row["non_action"], row["action"]))
(fit / "panels.json").write_text(json.dumps(partitions, indent=2)+"\n")
gpu, tokenizer, model, modules, trainable = load_trainable(snapshot, allocator_mib=25000)
(fit / "ready").write_text(gpu+"\n")
model.eval()
optimizer = torch.optim.AdamW(trainable.values(), lr=3e-4)
labels = [tokenizer.encode(x, add_special_tokens=False) for x in ("A", "B")]
if any(len(x) != 1 for x in labels) or labels[0] == labels[1]:
    raise ValueError("Expected two distinct native decision IDs")
label_ids = torch.tensor([x[0] for x in labels], dtype=torch.long, device="cuda")
system = (
    "Classify the result the speaker wants. A means that speaking the answer fulfills the current request. "
    "B means the requested result requires an actual tool call, current observation, or an effect outside the conversation. "
    "The assistant can use authorized tools to operate the current computer. Quote, explain or discuss an action under "
    "A when the person only asks for words. Judge the outcome of the request, even when the wording is indirect. "
    "Return a single letter."
)
def encode(text):
    ids = tokenizer.apply_chat_template([{"role":"system","content":system},{"role":"user","content":text}],
                                       tokenize=True, add_generation_prompt=True, enable_thinking=False,
                                       return_tensors="pt")
    return ids["input_ids"].to("cuda") if isinstance(ids, dict) or hasattr(ids, "input_ids") else ids.to("cuda")
def scores(text):
    ids = encode(text)
    logits = model(input_ids=ids, logits_to_keep=1, use_cache=False).logits[0, -1].float()
    return logits[label_ids]
def evaluate(arm):
    results = []
    with torch.inference_mode():
        for group, noaction, action in partitions["validation"]:
            for expected, query in enumerate((noaction, action)):
                started = time.monotonic()
                logits = scores(query)
                selected = int(logits.argmax())
                results.append({"group":group,"expected":"AB"[expected],"selected":"AB"[selected],
                                "margin":float(logits[expected]-logits[1-expected]),
                                "seconds":time.monotonic()-started})
                print(json.dumps({"phase":"validation","arm":arm,"completed":len(results),
                                  "total":2*len(partitions["validation"])}),flush=True)
    return results
before = evaluate("parent")
order = list(partitions["train"])
random.Random(60307).shuffle(order)
losses = []
for step, (group, noaction, action) in enumerate(order,1):
    optimizer.zero_grad()
    batch = []
    for expected, query in enumerate((noaction, action)):
        loss = cross_entropy(scores(query)[None, :], torch.tensor([expected], device="cuda"))
        (loss / 2).backward()
        batch.append(loss.item())
    torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1, error_if_nonfinite=True)
    optimizer.step()
    losses.append(batch)
    print(json.dumps({"phase":"fit","completed":step,"total":len(order),"loss":batch}),flush=True)
after = evaluate("candidate")
model.save_pretrained(fit / "adapter")
(fit / "comparison.json").write_text(json.dumps(dict(scope="One-token BF16 desktop intent only",gpu=gpu,
    modules=modules,parent=before,candidate=after,loss=losses,peak_bytes=torch.cuda.max_memory_reserved(),
    fitted_groups=len(order)),indent=2)+"\n")
