"""CPU inference for a compact transcript and conversation addressee model."""

from hashlib import sha256
import json
from math import exp, isfinite
import os
from pathlib import Path


def model_input(assistant, context, speech):
    return f"Assistant name: {assistant}. Previous speech: {' '.join(context)[-520:]}", speech[:720]


def configured_addressee():
    directory = os.environ.get("PHOSPHOR_ADDRESSEE_MODEL_DIR", "")
    if not directory:
        return None
    check = os.environ.get("PHOSPHOR_ADDRESSEE_CHECK_DIR", "")
    delivery = os.environ.get("PHOSPHOR_ADDRESSEE_DELIVERY_DIR", "")
    quotation = os.environ.get("PHOSPHOR_QUOTATION_MODEL_DIR", "")
    return AddresseeModel(Path(directory), check=AddresseeModel(Path(check)) if check else None,
                          delivery=AddresseeModel(Path(delivery)) if delivery else None,
                          quotation=AddresseeModel(Path(quotation)) if quotation else None)


class AddresseeModel:
    def __init__(self, directory, *, check=None, delivery=None, quotation=None):
        from onnxruntime import InferenceSession, SessionOptions
        from tokenizers import Tokenizer

        manifest = json.loads((directory / "addressee.json").read_text())
        self.threshold = float(manifest["threshold"])
        self.assistant = manifest["assistant"]
        self.check = check
        self.delivery = delivery
        self.quotation = quotation
        if not isfinite(self.threshold) or not 0 < self.threshold < 1 or manifest["schema"] != 1:
            raise ValueError("Invalid public addressee bundle metadata")
        for name in ("model.onnx", "tokenizer.json"):
            digest = sha256()
            with (directory / name).open("rb") as file:
                for block in iter(lambda: file.read(2**20), b""):
                    digest.update(block)
            if digest.hexdigest() != manifest["files"][name]:
                raise ValueError(f"Invalid public addressee bundle file: {name}")

        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=160)
        options = SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = InferenceSession(str(directory / "model.onnx"), sess_options=options,
                                        providers=["CPUExecutionProvider"])

    def score(self, heard, context=()):
        import numpy as np

        first, second = model_input(self.assistant, context, heard)
        prompt = self.tokenizer.encode(first, second)
        logits = self.session.run(None, {
            "input_ids": np.asarray([prompt.ids], dtype=np.int64),
            "attention_mask": np.asarray([prompt.attention_mask], dtype=np.int64),
        })[0][0]
        difference = float(logits[1] - logits[0])
        if not isfinite(difference):
            raise ValueError("Nonfinite public addressee score")
        probability = 1 / (1 + exp(-max(-80.0, min(80.0, difference))))
        if self.check is not None and self.threshold <= probability < 0.5:
            if self.check.score(heard, context) < self.check.threshold:
                if self.delivery is None or self.delivery.score(heard, context) < 0.5:
                    return 0.0
        return probability
