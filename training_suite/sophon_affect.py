"""Learned utterance-level affect controls for the original English Sophon renderer."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re


STYLES = (
    "anger", "breath", "cadence", "fear", "intimate", "joy", "laugh", "relief",
    "restraint", "sadness", "sigh", "sly", "speech_laugh", "suggestive", "sultry",
    "surprise", "teasing", "whisper",
)
GRADES = ("light", "strong")
POINT_CUE_GUIDANCE = (
    "For natural spoken delivery, use [breath], [laughter], [cough], [sigh], [cry], [clear] or [gasp] "
    "only when the situation warrants the sound. Use <strong>phrase</strong> for emphasis and "
    "<laughter>words</laughter> for speech through laughter. Ordinary speech needs no cue. "
    "Keep the content, requested words and verified facts intact."
)
AFFECT_GUIDANCE = (
    "You can optionally begin the spoken response with one valid delivery control, for example [affect=joy:light]. "
    "Allowed lower-case styles: " + ", ".join(STYLES) + ". Use a grade of light or strong. "
    "Choose the affect and strength from the conversation's intent, circumstances and the speaker's tone. "
    "Place it before the words and all point cues; omit it for neutral speech. Keep the example and instructions unspoken."
)
_DIRECTIVE = re.compile(r"\[affect=([a-z_]+):([a-z]+)\]")


@dataclass(frozen=True)
class AffectCue:
    style: str
    grade: str

    def __post_init__(self):
        if self.style not in STYLES or self.grade not in GRADES:
            raise ValueError("Unknown Sophon affect style or strength")

    def as_dict(self):
        return {"style": self.style, "grade": self.grade}


def split_affect(text: str) -> tuple[AffectCue | None, str]:
    """Parse one optional leading delivery directive without changing spoken words."""
    stripped = text.lstrip()
    match = _DIRECTIVE.match(stripped)
    if match is None:
        return None, text
    remaining = stripped[match.end():].lstrip()
    if not remaining or "[affect=" in remaining:
        raise ValueError("Affect requires one leading control and speakable text")
    return AffectCue(*match.groups()), remaining


@dataclass(frozen=True)
class AffectProfile:
    policy: dict
    commands: dict

    @classmethod
    def load(cls, path: Path):
        data = json.loads(path.read_text())
        policy = data["policy"]
        if not policy.get("harmonic_contrast") or not policy.get("prosody_modulation"):
            raise ValueError("Unsupported learned Sophon affect policy")
        for key in ("maximum_mel_shift_db", "low_frequency_flat_hz", "low_frequency_cutoff_hz", "activity_floor"):
            if type(policy.get(key)) not in (int, float) or not math.isfinite(policy[key]):
                raise ValueError("Invalid learned Sophon affect policy")
        if not (0 < policy["maximum_mel_shift_db"] <= 3
                and 0 < policy["low_frequency_flat_hz"] < policy["low_frequency_cutoff_hz"] <= 12000):
            raise ValueError("Invalid native mel shift bounds")
        commands = data["commands"]
        if set(commands) != set(STYLES):
            raise ValueError("Incomplete learned Sophon affect cue vocabulary")
        for name, grades in commands.items():
            if set(grades) != set(GRADES):
                raise ValueError(f"Incomplete learned affect strengths for {name}")
            for command in grades.values():
                if (len(command) != 4 or any(type(value) not in (int, float) or not math.isfinite(value)
                                          or abs(value) > bound + 1e-9
                                          for value, bound in zip(command, (3., 4., 1.5, 2.), strict=True))):
                    raise ValueError(f"Invalid learned native affect command for {name}")
        return cls(policy, commands)

    def command(self, cue: AffectCue):
        return self.commands[cue.style][cue.grade]


def _mel_centers(bands):
    import numpy as np

    spacing = 200. / 3.
    transition = 1000.
    transition_mel = transition / spacing
    log_step = np.log(6.4) / 27.
    last = transition_mel + np.log(12000. / transition) / log_step
    mel = np.linspace(0., last, bands + 2)[1:-1]
    return np.where(mel < transition_mel, mel * spacing, transition * np.exp(log_step * (mel - transition_mel)))


def acoustic_controls(mel, cue: AffectCue, profile: AffectProfile):
    """Apply the learned causal activity/accent response to the original mel clock."""
    import numpy as np
    from scipy.signal import lfilter
    import torch
    from torch.nn import functional as F

    if mel.ndim != 3 or mel.shape[:2] != (1, 80) or not mel.shape[-1]:
        raise ValueError("Expected the native single-stream 80-band mel clock")
    policy = profile.policy
    raw = mel[0].float().cpu().numpy()
    amount = np.asarray(profile.command(cue))
    energy = .5 * np.logaddexp.reduce(2. * raw[:45], axis=0)
    history, _ = lfilter([.12], [1., -.88], energy, zi=np.asarray([.88 * energy[0]]))
    accent = np.tanh((energy - history) / .75)
    activity = np.clip((raw.mean(axis=0) - policy["activity_floor"]) / 1.5, 0, 1)
    commands = activity[:, None] * (amount[:2] + accent[:, None] * amount[2:]).clip((-3., -4.), (3., 4.))
    past = np.pad(commands, ((2, 0), (0, 0)), mode="edge")
    commands = .55 * past[2:] + .30 * past[1:-1] + .15 * past[:-2]
    centers = _mel_centers(raw.shape[0])
    smooth = F.avg_pool1d(F.pad(mel.transpose(1, 2), (3, 3), mode="replicate"), 7, stride=1)
    detail = raw - smooth[0].T.cpu().numpy()
    blend = np.clip((policy["low_frequency_cutoff_hz"] - centers)
                    / (policy["low_frequency_cutoff_hz"] - policy["low_frequency_flat_hz"]), 0., 1.)
    limit = policy["maximum_mel_shift_db"] * np.log(10.) / 20.
    moved = np.empty_like(raw)
    for index, pitch in enumerate(commands[:, 0]):
        warped = np.interp(centers * np.exp2(-pitch / 12.), centers, detail[:, index])
        moved[:, index] = raw[:, index] + blend * np.clip(warped - detail[:, index], -limit, limit)
    harmonics = torch.from_numpy(moved).to(mel)[None]
    weight = np.minimum(np.clip((centers - 120.) / 220., 0., 1.),
                        np.clip((4100. - centers) / 1800., 0., 1.))
    weight = torch.as_tensor(weight, device=mel.device, dtype=mel.dtype)[None, :, None]
    smooth = F.avg_pool1d(F.pad(harmonics.transpose(1, 2), (3, 3), mode="replicate"), 7, stride=1).transpose(1, 2)
    gain = torch.as_tensor(commands[:, 1], device=mel.device, dtype=mel.dtype) * (np.log(10.) / 20.)
    harmonics = harmonics + torch.tanh((harmonics - smooth) / .35) * weight * gain
    commands[:, 1] *= -3.
    if not torch.isfinite(harmonics).all() or not np.isfinite(commands).all():
        raise ValueError("Nonfinite learned Sophon affect response")
    return harmonics, torch.as_tensor(commands, dtype=mel.dtype, device=mel.device)


class _SourceControl:
    def __init__(self, hift, commands):
        self.commands = commands
        self.sine = hift.m_source.l_sin_gen

    def offsets(self):
        if self.sine._abs is None:
            raise ValueError("Affect requires the original absolute-phase native HiFT")
        return [row[3] for row in self.sine._abs]

    @staticmethod
    def activity(pitch):
        value = ((pitch - 65.) / 35.).clamp(0., 1.)
        return value.square() * (3. - 2. * value)

    def pitch(self, module, inputs, output):
        import torch

        offsets = torch.as_tensor(self.offsets(), device=output.device)
        frames = offsets[:, None] + torch.arange(output.shape[-1], device=output.device)[None]
        return output * torch.exp2(self.activity(output) * self.commands[frames, 0] / 12.)

    def noise(self, module, inputs, output):
        import torch

        harmonic_noise, voiced, noise = output
        pitch = inputs[0]
        samples = pitch.shape[1]
        if samples % 480:
            raise ValueError("Unexpected original HiFT frame clock")
        offsets = torch.as_tensor(self.offsets(), device=pitch.device)
        position = torch.arange(samples, device=pitch.device)
        frame = offsets[:, None] + position[None] // 480
        fraction = (position % 480).to(pitch.dtype) / 480
        channel = self.commands[:, 1]
        gain_db = channel[(frame - 1).clamp_min(0)] * (1. - fraction) + channel[frame] * fraction
        adjustment = noise * (torch.exp(gain_db[..., None] * self.activity(pitch) * (math.log(10.) / 20.)) - 1.)
        return harmonic_noise + adjustment, voiced, noise + adjustment


def install_renderer(engine, profile: AffectProfile):
    """Keep affect strictly request-local and retain the unchanged neutral path."""
    from collections import defaultdict
    import torch

    stock_after_mel = engine.Render.after_mel
    stock_hift_batch = engine.EN._hift_batch

    def after_mel(render, mel, final):
        cue = getattr(render, "affect_cue", None)
        if cue is None:
            return stock_after_mel(render, mel, final)
        previous = getattr(render, "_affect_raw_mel", None)
        raw = mel if previous is None else torch.cat((previous, mel), dim=-1)
        render._affect_raw_mel = raw
        shaped, commands = acoustic_controls(raw, cue, profile)
        render._affect_commands = commands
        return stock_after_mel(render, shaped[..., -mel.shape[-1]:], final)

    def hift_batch(hift, requests):
        if not any(getattr(render, "affect_cue", None) for render, _, _ in requests):
            return stock_hift_batch(hift, requests)
        groups = defaultdict(list)
        for index, request in enumerate(requests):
            render = request[0]
            groups[render if getattr(render, "affect_cue", None) else None].append((index, request))
        output = [None] * len(requests)
        for render, members in groups.items():
            with ExitStack() as hooks:
                if render is not None:
                    control = _SourceControl(hift, render._affect_commands)
                    if control.commands[:, 0].any():
                        hooks.enter_context(hift.f0_predictor.register_forward_hook(control.pitch))
                    if control.commands[:, 1].any():
                        hooks.enter_context(control.sine.register_forward_hook(control.noise))
                audio = stock_hift_batch(hift, [request for _, request in members])
                for (index, _), value in zip(members, audio, strict=True):
                    output[index] = value
        return output

    engine.Render.after_mel = after_mel
    engine.EN._hift_batch = hift_batch

    def restore():
        engine.Render.after_mel = stock_after_mel
        engine.EN._hift_batch = stock_hift_batch

    return restore
