"""The original DuplexJev acoustic encoder and a learned local turn readout."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
from threading import Thread
from time import monotonic, monotonic_ns

import numpy as np

from training_suite.models.duplex_turn_readout import TURN_STATES
from training_suite.sophon_acoustic_protocol import INPUT_FRAME_BYTES

RATE = 16000
WINDOW_FRAMES = 300


def verify_file(root: Path, name: str, digest: str) -> Path:
    path = root / name
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"duplex component checksum mismatch: {name}")
    return path


def load_native_turn_projector(root: Path, upstream_finetune: Path):
    """Retain the original language-aligned projection before the compact turn readout."""
    import torch
    from safetensors.torch import load_file

    source = str(upstream_finetune.resolve(strict=True))
    if source not in sys.path:
        sys.path.insert(0, source)
    from sophon_swift.modeling_duplexjev import DuplexJevConfig, DuplexJevProjector

    metadata = json.loads((root / "encoder.json").read_text())
    files = metadata["files"]
    config = verify_file(root, "projector-config.json", files["projector-config.json"]["sha256"])
    weights = verify_file(root, "projector.safetensors", files["projector.safetensors"]["sha256"])
    model = DuplexJevProjector(DuplexJevConfig.from_dict(json.loads(config.read_text()))).to(dtype=torch.bfloat16)
    model.load_state_dict(load_file(weights, device="cpu"), strict=True)
    model.eval().requires_grad_(False)
    return model


class DuplexAcousticEncoder:
    """Load the exact native audio tower without loading the 4B language model."""

    def __init__(self, root: Path, upstream_finetune: Path, *, device="cpu"):
        import torch
        from safetensors.torch import load_file
        from transformers import WhisperFeatureExtractor

        source = upstream_finetune.resolve(strict=True)
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
        from sophon_swift.configuration_qwen3_asr_encoder import Qwen3ASREncoderConfig
        from sophon_swift.modeling_qwen3_asr_encoder import Qwen3ASREncoder, _get_feat_extract_output_lengths

        root = root.resolve(strict=True)
        metadata = json.loads((root / "encoder.json").read_text())
        files = metadata["files"]
        config_path = verify_file(root, "encoder-config.json", files["encoder-config.json"]["sha256"])
        verify_file(root, "preprocessor_config.json", files["preprocessor_config.json"]["sha256"])
        weights = verify_file(root, "encoder.safetensors", files["encoder.safetensors"]["sha256"])
        config = Qwen3ASREncoderConfig.from_dict(json.loads(config_path.read_text()))
        self.encoder = Qwen3ASREncoder(config).to(device="cpu", dtype=torch.bfloat16)
        self.encoder.load_state_dict(load_file(weights, device="cpu"), strict=True)
        self.encoder.to(device=device).eval()
        self.device = torch.device(device)
        self.extractor = WhisperFeatureExtractor.from_pretrained(root, local_files_only=True)
        self.stack = int(metadata["stack_factor"])
        self.output_lengths = _get_feat_extract_output_lengths
        self.config = config

    def features(self, pcm: bytes):
        import torch

        if not pcm or len(pcm) % 2:
            raise ValueError("duplex turn PCM must be nonempty mono s16le")
        waveform = np.frombuffer(pcm[-RATE * 2 * 6:], dtype="<i2").astype(np.float32) / 32768
        # The source Swift processor right-pads each observed prefix to an
        # integral number of mel-to-language positions before feature extraction.
        step = 160 * self.config.encoder_ds_factor * self.stack
        padded = -(-max(len(waveform), 320) // step) * step
        waveform = np.pad(waveform, (0, padded - len(waveform)))
        with torch.inference_mode():
            extracted = self.extractor([waveform], sampling_rate=RATE, padding="longest", pad_to_multiple_of=160,
                                       truncation=False, return_attention_mask=True, return_tensors="pt")
            values = torch.as_tensor(extracted.input_features).to(device=self.device, dtype=torch.bfloat16)
            lengths = torch.as_tensor(extracted.attention_mask).sum(-1).to(device=self.device, dtype=torch.int64)
            frames = int(self.output_lengths(lengths, self.encoder.n_window)[0])
            return self.encoder(values, audio_len=lengths).last_hidden_state[0, :frames].float()


class LearnedDuplexTurnPolicy:
    def __init__(self, root: Path, upstream_finetune: Path, *, device="cpu"):
        import torch
        from safetensors.torch import load_file
        from training_suite.models.duplex_turn_readout import make_turn_readout

        descriptor = json.loads((root / "readout.json").read_text())
        if descriptor["states"] != list(TURN_STATES):
            raise ValueError("unexpected learned duplex decision states")
        self.threshold = float(descriptor["finished_threshold"])
        if not 0 <= self.threshold <= 1:
            raise ValueError("invalid calibrated duplex threshold")
        self.schedule = tuple((int(row["silence_ms"]), float(row["threshold"]))
                              for row in descriptor.get("causal_schedule", ()))
        self.checkpoints = tuple(delay for delay, _ in self.schedule)
        if self.schedule and (self.schedule[0][0] != 200 or
                any(not 0 <= threshold <= 1 for _, threshold in self.schedule) or
                any(a[0] >= b[0] or a[1] < b[1] for a, b in zip(self.schedule, self.schedule[1:]))):
            raise ValueError("invalid causal duplex threshold schedule")
        self.encoder = DuplexAcousticEncoder(root, upstream_finetune, device=device)
        self.projector = None
        if descriptor.get("feature_space") == "native_projector":
            metadata = json.loads((root / "encoder.json").read_text())
            if descriptor["projector_sha256"] != metadata["files"]["projector.safetensors"]["sha256"]:
                raise ValueError("turn readout belongs to a different native projector")
            self.projector = load_native_turn_projector(root, upstream_finetune).to(device=device)
        self.readout = make_turn_readout(descriptor["architecture"], descriptor["input_size"], descriptor["hidden_size"])
        weights = verify_file(root, "readout.safetensors", descriptor["readout_sha256"])
        self.readout.load_state_dict(load_file(weights, device="cpu"), strict=True)
        self.readout.eval()

    def __call__(self, pcm: bytes) -> dict[str, float]:
        import torch

        encoded = self.encoder.features(pcm)
        with torch.inference_mode():
            if self.projector is not None:
                encoded = self.projector(encoded[None].to(torch.bfloat16))[0].float()
            # The compact recurrent readout is fast on the host. Keeping it
            # there also avoids a cuDNN GRU dependency on embedded runtimes.
            encoded = encoded.cpu()
            probabilities = self.readout(encoded[None], torch.tensor([len(encoded)])).softmax(-1)[0].tolist()
        return dict(zip(TURN_STATES, probabilities))

    def threshold_at(self, silence_ms):
        return next((threshold for delay, threshold in reversed(self.schedule) if silence_ms >= delay), self.threshold)


@dataclass(frozen=True)
class TurnAssessment:
    epoch: int
    through_seq: int
    silence_ms: int
    activity_id: str
    probabilities: dict[str, float] | None
    elapsed_s: float
    check_ms: int | None = None


class DuplexTurnGate:
    """Run native turn inference concurrently with capture and speculative drafts."""

    def __init__(self, scorer, *, log=None, native_timing=False):
        self.min_voiced_ms = 120 if native_timing else 320
        self.preroll_frames = 29 if native_timing else 20
        self.scorer = scorer
        self.native_timing = native_timing
        self.previous_reply = ''
        self.log = log or (lambda **_fields: None)
        # The native model receives the complete buffered utterance. The
        # compact readout was trained against its original six-second window.
        self.frames = deque(maxlen=1500 if native_timing else WINDOW_FRAMES)
        self.epoch = 0
        self.start_seq = 0
        self.last_checked = -1000
        self.last_delay = 0
        self.results = SimpleQueue()
        self.inflight = False
        self.latest = None

    def append(self, seq, pcm):
        if len(pcm) != INPUT_FRAME_BYTES:
            raise ValueError("unexpected duplex PCM frame size")
        self.frames.append((seq, pcm))

    def begin(self, seq):
        self.start_seq = max(0, seq - self.preroll_frames)
        self.resume()

    def resume(self):
        self.epoch += 1
        self.latest = None
        self.last_checked = -1000
        self.last_delay = 0

    def observe(self, seq, silence_ms, voiced_ms):
        try:
            result = self.results.get_nowait()
        except Empty:
            pass
        else:
            self.inflight = False
            if result.epoch == self.epoch:
                self.latest = result
        schedule = getattr(self.scorer, "checkpoints", ())
        delay = next((value for value in schedule if self.last_delay < value <= silence_ms), None)
        interval = 10 if silence_ms >= 200 else 50
        if self.inflight or voiced_ms < self.min_voiced_ms:
            return
        if schedule and delay is None:
            return
        if not schedule and (seq - self.last_checked < interval or 0 < silence_ms < 200):
            return
        pcm = b"".join(frame for index, frame in self.frames if index >= self.start_seq)
        if not pcm:
            return
        self.inflight, self.last_checked = True, seq
        if delay is not None:
            self.last_delay = delay
        epoch = self.epoch
        previous_reply = self.previous_reply
        activity_id = f"duplex-{monotonic_ns()}"

        started = monotonic()

        def finish(probabilities):
            elapsed = monotonic() - started
            self.results.put(TurnAssessment(epoch, seq, silence_ms, activity_id, probabilities, elapsed, delay))
            self.log(event="duplex_turn_assessed", activity_id=activity_id, phase="end",
                     status="ok" if probabilities and epoch == self.epoch else "superseded" if probabilities else "error",
                     probability_finished=probabilities.get("finished") if probabilities else None,
                     probability_backchannel=probabilities.get("backchannel") if probabilities else None,
                     probability_continuing=probabilities.get("continuing") if probabilities else None,
                     probability_waiting=probabilities.get("waiting") if probabilities else None,
                     previous_reply_chars=len(previous_reply),
                     silence_ms=silence_ms, check_ms=delay, elapsed_s=elapsed)

        self.log(event="duplex_turn_assessment_started", activity_id=activity_id, phase="start", silence_ms=silence_ms,
                 check_ms=delay, received_pcm_bytes=len(pcm))
        if callable(getattr(self.scorer, "submit", None)):
            self.scorer.submit(self.start_seq, seq, previous_reply, finish)
            return

        def score():
            try:
                if self.native_timing:
                    probabilities = self.scorer(pcm, previous_reply=previous_reply)
                else:
                    probabilities = self.scorer(pcm)
            except (RuntimeError, ValueError, OSError) as error:
                self.log(event="duplex_turn_assessment_failed", error_type=type(error).__name__)
                probabilities = None
            finish(probabilities)

        Thread(target=score, name="phosphor-learned-duplex", daemon=True).start()

    def backchannel(self, last_speech_seq):
        """The original backchannel comparison applies only to current audio."""
        result = self.latest
        if not result or not result.probabilities or result.through_seq < last_speech_seq:
            return False
        scores = result.probabilities
        return scores["backchannel"] >= .5 and scores["backchannel"] > scores["finished"]

    def ready(self, last_speech_seq):
        result = self.latest
        threshold = self.scorer.threshold
        if result and callable(getattr(self.scorer, "threshold_at", None)):
            threshold = self.scorer.threshold_at(result.check_ms if result.check_ms is not None else result.silence_ms)
        return bool(result and result.probabilities and result.silence_ms >= 200
                    and result.through_seq >= last_speech_seq
                    and result.probabilities.get("finished", 0.) >= threshold)
