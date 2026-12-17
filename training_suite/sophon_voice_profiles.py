"""Launch the pinned standalone Sophon worker with two baked English voices.

The worker creates a Render before its first Session.refresh. The launcher
replaces only that request's Stream, following the pinned E2E decoder's
request-local voice projection. The 216-frame prompts and the 192-to-80
speaker projection match the original English Stream ABI. Named requests
own their prompt tensors, solver states, and prompt key/value states.

Each scheduler pass drains one terminal chunk per stream so the next chunk
can read the decoder and vocoder history from its predecessor.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import runpy
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from inspect import unwrap
from pathlib import Path
from types import FunctionType
from typing import TYPE_CHECKING

from training_suite.sophon_causal_drain import fence_terminal_drains
from training_suite.sophon_affect import AffectCue, AffectProfile, install_renderer

if TYPE_CHECKING:
    from torch import Tensor

UPSTREAM_REVISION = "2eddefbdee84fe32e4b27b8c1b67b5e3af0e68b6"
_UPSTREAM_FILES = {
    "engine220.py": "234ec1418c5d4309d33500e90dfec3ecf7526d20e96a41d66cf975b6e8941adf",
    "talker220_server.py": "5773ee9fb78709e34bd3b9b5574fa1f49010445c1a7f3cc3012c908f83336f93",
    "e2v2_stream.py": "efefc8182aec65636e216e81905a9db35f682aafdc11fd8e40bdf8f0e6cf86e6",
    "e2v2_kvc.py": "66c846b8a25e355a9e411d8f03caecc90f0e4b2823fb50fc11958a36344c9d3c",
}
_ORIGINAL_VOICE_SHA256 = "eab092b6fdcbd991340919ac6ccb0f1396f7d850ab4d48312f954a851cfbb072"
_DECODER_SHA256 = "f7cea4a8843b2c808dd26de962717eda37856dd764631f076aee832d44770872"
_APPROVED_PROFILES = {
    "synthetic_a": "c61c0ffccd2d3e6c969968af6046e4b664933802b9c142125b02dbb783254471",
    "synthetic_b": "1e3cce4609f81ed2fb39481e972bd8890cbd7d09fa6e945cd4982d7d21368494",
}
_PROMPT_SHAPE = (1, 80, 216)
_SPEAKER_SHAPE = (1, 192)


def _verify_sha256(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Sophon SHA-256 mismatch for {path}")


@dataclass(frozen=True)
class VoicePrompt:
    mu: Tensor
    mel: Tensor
    speaker: Tensor

    @classmethod
    def from_baked_payload(cls, payload: bytes) -> VoicePrompt:
        import torch
        from safetensors.torch import load

        tensors = load(payload)
        for name, shape in (
            ("prompt_mu.en", _PROMPT_SHAPE),
            ("prompt_mel.en", _PROMPT_SHAPE),
            ("spk.en", _SPEAKER_SHAPE),
        ):
            tensor = tensors.get(name)
            if (
                tensor is None or tuple(tensor.shape) != shape or tensor.device.type != "cpu"
                or tensor.dtype != torch.float32 or not bool(tensor.isfinite().all())
            ):
                raise ValueError(f"invalid Sophon English voice tensor {name}; expected finite float32 {shape}")
        speaker = tensors["spk.en"]
        if not torch.allclose(speaker.norm(dim=-1), torch.ones(1), atol=1e-5, rtol=0):
            raise ValueError("baked Sophon English speaker embedding must have unit norm")
        return cls(tensors["prompt_mu.en"], tensors["prompt_mel.en"], speaker)


def _load_profiles(paths: Mapping[str, Path]) -> dict[str, VoicePrompt]:
    if paths.keys() != _APPROVED_PROFILES.keys():
        raise ValueError("the profile worker requires both approved English assets")
    profiles = {}
    for name, path in paths.items():
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != _APPROVED_PROFILES[name]:
            raise ValueError(f"Sophon baked asset SHA-256 mismatch for {name}")
        profiles[name] = VoicePrompt.from_baked_payload(payload)
    return profiles


def _select_voice(language: str, voice: str | None, profiles: Mapping[str, VoicePrompt]) -> str | None:
    if language not in ("zh", "en", "ja"):
        raise ValueError("unsupported Sophon language")
    if voice is None or voice == "" or voice == f"brand_{language}":
        return None
    if not isinstance(voice, str) or voice not in profiles:
        raise ValueError("unknown voice or voice/language mismatch")
    if language != "en":
        raise ValueError("the named Sophon profiles require English")
    return voice


def _with_local_cache(function: Callable, name: str) -> FunctionType:
    original = unwrap(function)
    if not isinstance(original, FunctionType) or name not in original.__globals__:
        raise RuntimeError(f"pinned Sophon routine has an incompatible {name} cache")
    local = FunctionType(
        original.__code__,
        {**original.__globals__, name: {}},
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )
    local.__kwdefaults__ = original.__kwdefaults__
    return local


def _session_class(
    stock_session: type, profiles: Mapping[str, VoicePrompt], prompt_kv: Callable | None = None,
    affect_profile: AffectProfile | None = None,
) -> type:
    import torch

    class ProfiledSession(stock_session):
        def __init__(self, core, lang, voice_key, emit):
            self._affect_cue = None
            if isinstance(voice_key, str) and "\x1f" in voice_key:
                voice_key, style, grade = voice_key.split("\x1f")
                if affect_profile is None or lang != "en":
                    raise ValueError("Learned affect is unavailable for this speech worker")
                self._affect_cue = AffectCue(style, grade)
            self._profile_name = _select_voice(lang, voice_key, profiles)
            self._profile_renderer = None
            super().__init__(core, lang, voice_key, emit)

        def refresh(self, core, j, curj=0):
            if self._affect_cue is not None:
                self.R.affect_cue = self._affect_cue
            if self._profile_name is not None and self.R is not self._profile_renderer:
                old = self.R.v2
                if (
                    tuple(old.mur.shape) != _PROMPT_SHAPE or tuple(old.mr.shape) != _PROMPT_SHAPE
                    or tuple(old.spk.shape) != (1, 80)
                ):
                    raise RuntimeError("the stock English Sophon Stream has an incompatible voice ABI")
                source = profiles[self._profile_name]
                stream_type = type(old)
                stream = stream_type.__new__(stream_type)
                with torch.no_grad():
                    mu = source.mu.to(device=old.mur.device, dtype=old.mur.dtype, copy=True).contiguous()
                    mel = source.mel.to(device=old.mr.device, dtype=old.mr.dtype, copy=True).contiguous()
                    speaker = core.aff(source.speaker.to(device=old.spk.device, copy=True))
                    if speaker.shape != old.spk.shape or not bool(speaker.isfinite().all()):
                        raise RuntimeError("Sophon speaker projection returned invalid conditioning")
                    _with_local_cache(stream_type.__init__, "_PS")(
                        stream, core.dec, mu, mel, speaker, ch=old.ch, left=old.left, nt=old.nt, cfg=old.cfg,
                    )
                    if prompt_kv is not None:
                        # The stock KV path reads Stream.pkv when it is populated.
                        _with_local_cache(prompt_kv, "_PKV")(stream)
                self.R.v2 = stream
                self._profile_renderer = self.R
            return super().refresh(core, j, curj)

    return ProfiledSession


def _websocket_class(stock_socket: type, profiles: Mapping[str, VoicePrompt],
                     affect_profile: AffectProfile | None = None) -> type:
    from aiohttp import WSCloseCode, WSMessage, WSMsgType

    class ProfiledWebSocket(stock_socket):
        _voice_selected = False

        async def receive(self, timeout=None):
            message = await super().receive(timeout=timeout)
            if message.type != WSMsgType.TEXT or self._voice_selected:
                return message
            try:
                event = json.loads(message.data)
            except ValueError:
                return message
            if not isinstance(event, dict) or event.get("type") != "start":
                return message
            language = event.get("lang")
            if language is None or language == "":
                language = "zh"
            try:
                profile = _select_voice(language, event.get("voice"), profiles)
            except ValueError as exc:
                await self.send_json({"type": "error", "code": "invalid_voice", "message": str(exc)})
                await self.close(code=WSCloseCode.POLICY_VIOLATION)
                return WSMessage(WSMsgType.CLOSED, None, None)
            cue = None
            try:
                if "affect" in event:
                    value = event["affect"]
                    if (affect_profile is None or language != "en" or not isinstance(value, dict)
                            or set(value) != {"style", "grade"}):
                        raise ValueError("Learned affect is unavailable or invalid for this speech worker")
                    cue = AffectCue(**value)
            except ValueError as exc:
                await self.send_json({"type": "error", "code": "invalid_affect", "message": str(exc)})
                await self.close(code=WSCloseCode.POLICY_VIOLATION)
                return WSMessage(WSMsgType.CLOSED, None, None)
            self._voice_selected = True
            if profile is not None:
                await self.send_json({"type": "voice.ready", "voice": profile, "language": language})
            if cue is not None:
                await self.send_json({"type": "affect.ready", **cue.as_dict()})
                event["voice"] = "\x1f".join((event.get("voice") or "", cue.style, cue.grade))
                return WSMessage(WSMsgType.TEXT, json.dumps(event), message.extra)
            return message

    return ProfiledWebSocket


def _launch(engine_dir: Path, model_dir: Path, profiles: Mapping[str, VoicePrompt], port: int, *, run_server=None) -> None:
    from aiohttp import web

    server = engine_dir / "talker220_server.py"
    saved_argv, saved_path = sys.argv, sys.path.copy()
    saved_model_dir = os.environ.get("SOPHON_MODEL_DIR")
    stock_socket = web.WebSocketResponse
    os.environ["SOPHON_MODEL_DIR"] = str(model_dir)
    sys.path[:0] = [str(engine_dir), str(engine_dir.parent)]
    sys.argv = [str(server), "--port", str(port)]
    try:
        engine = importlib.import_module("engine220")
        if Path(engine.__file__).resolve() != engine_dir / "engine220.py":
            raise RuntimeError("Sophon engine was imported from an unexpected directory")
        prompt_kv = None
        if os.environ.get("E2V2_KVC") == "1" or os.environ.get("S220_E2B_ALL", "1") == "1":
            kv = importlib.import_module("e2v2_kvc")
            if Path(kv.__file__).resolve() != engine_dir / "e2v2_kvc.py":
                raise RuntimeError("Sophon KV module was imported from an unexpected directory")
            prompt_kv = kv.prompt_kv
        stock_session = engine.Session
        affect_path = model_dir / "affect-controls.json"
        affect_profile = AffectProfile.load(affect_path) if affect_path.is_file() else None
        profiled_session = _session_class(stock_session, profiles, prompt_kv, affect_profile)
        stock_take = fence_terminal_drains(engine)
        restore_affect = install_renderer(engine, affect_profile) if affect_profile is not None else None
        try:
            engine.Session = profiled_session
            # The original server creates this response before it constructs its
            # first Session. Intercept only the start frame in this worker process.
            web.WebSocketResponse = _websocket_class(stock_socket, profiles, affect_profile)
            if run_server is None:
                runpy.run_path(str(server), run_name="__main__")
            else:
                run_server(server)
        finally:
            web.WebSocketResponse = stock_socket
            engine.Session = stock_session
            engine.Render.take = stock_take
            if restore_affect is not None:
                restore_affect()
    finally:
        sys.argv = saved_argv
        sys.path[:] = saved_path
        if saved_model_dir is None:
            os.environ.pop("SOPHON_MODEL_DIR", None)
        else:
            os.environ["SOPHON_MODEL_DIR"] = saved_model_dir


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path, help="Pinned Sophon source checkout")
    parser.add_argument("--model-dir", type=Path, default=os.environ.get("SOPHON_MODEL_DIR"))
    parser.add_argument("--profile-a", required=True, type=Path, help="Approved synthetic A voice safetensors")
    parser.add_argument("--profile-b", required=True, type=Path, help="Approved synthetic B voice safetensors")
    parser.add_argument("--port", type=int, default=8120)
    parser.add_argument("--check-only", action="store_true", help="Verify the pins and voice ABI on CPU")
    args = parser.parse_args(argv)
    if args.model_dir is None or not 1 <= args.port <= 65_535:
        parser.error("a standalone model directory and a valid TCP port are required")
    engine_dir = args.upstream.resolve() / "sophon_expressive"
    model_dir = args.model_dir.resolve()
    for filename, digest in _UPSTREAM_FILES.items():
        _verify_sha256(engine_dir / filename, digest)
    _verify_sha256(model_dir / "voices/chelsie.safetensors", _ORIGINAL_VOICE_SHA256)
    _verify_sha256(model_dir / "e2/model.safetensors", _DECODER_SHA256)
    profiles = _load_profiles({"synthetic_a": args.profile_a, "synthetic_b": args.profile_b})
    if args.check_only:
        print(json.dumps({"upstream_revision": UPSTREAM_REVISION, "device": "cpu", "voices": sorted(profiles)}))
        return
    _launch(engine_dir, model_dir, profiles, args.port)


if __name__ == "__main__":
    main()
