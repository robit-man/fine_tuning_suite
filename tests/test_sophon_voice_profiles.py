from __future__ import annotations

import asyncio
import hashlib
from threading import current_thread
from types import SimpleNamespace

import pytest

from training_suite import sophon_voice_profiles
from training_suite.sophon_voice_profiles import (
    VoicePrompt,
    _select_voice,
    _session_class,
    _websocket_class,
)

_PS = {}
_PKV = {}


@pytest.fixture
def voice_profiles():
    torch = pytest.importorskip("torch")
    return {
        key: VoicePrompt(
            torch.full((1, 80, 216), value),
            torch.full((1, 80, 216), -value),
            torch.nn.functional.one_hot(torch.tensor([index]), 192).float(),
        )
        for index, (key, value) in enumerate((("synthetic_a", 1.0), ("synthetic_b", 2.0)))
    }


def test_launch_fences_terminal_batches_and_restores_engine(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    web = pytest.importorskip("aiohttp.web")
    core = SimpleNamespace(th=current_thread(), _tick=1)

    class Render:
        def __init__(self):
            self.C = core
            self.chunks = iter([1, 2])

        def take(self, last, count):
            return next(self.chunks, None)

    engine = SimpleNamespace(__file__=tmp_path / "engine220.py", Render=Render, Session=object)
    original_take, original_socket = Render.take, web.WebSocketResponse
    monkeypatch.setenv("E2V2_KVC", "0")
    monkeypatch.setenv("S220_E2B_ALL", "0")
    monkeypatch.setattr(sophon_voice_profiles.importlib, "import_module", lambda _: engine)

    def server(path):
        assert path == tmp_path / "talker220_server.py"
        assert engine.Session is not object
        first, second = Render(), Render()
        assert first.take(True, 2) == 1
        assert first.take(True, 2) is None
        assert second.take(True, 2) == 1
        core._tick += 1
        assert first.take(True, 2) == 2
        raise RuntimeError("server exit")

    with pytest.raises(RuntimeError, match="server exit"):
        sophon_voice_profiles._launch(tmp_path, tmp_path, {}, 8120, run_server=server)

    assert Render.take is original_take
    assert engine.Session is object
    assert web.WebSocketResponse is original_socket


@pytest.mark.parametrize(("language", "voice"), [
    ("en", "missing"), ("en", []), ("en", "brand_ja"),
    ("zh", "synthetic_a"), ("ja", "synthetic_b"), ("fr", None),
])
def test_unknown_and_incompatible_voice_requests_fail_closed(voice_profiles, language, voice):
    with pytest.raises(ValueError):
        _select_voice(language, voice, voice_profiles)


def test_voice_tensors_match_the_baked_english_abi(voice_profiles):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import save

    voice = voice_profiles["synthetic_a"]
    tensors = {"prompt_mu.en": voice.mu, "prompt_mel.en": voice.mel, "spk.en": voice.speaker}
    validated = VoicePrompt.from_baked_payload(save(tensors))
    assert torch.equal(validated.mu, voice.mu)
    assert torch.equal(validated.mel, voice.mel)
    assert torch.equal(validated.speaker, voice.speaker)

    for name, invalid in (
        ("prompt_mu.en", voice.mu[:, :, :-1].contiguous()),
        ("prompt_mel.en", torch.full_like(voice.mel, float("nan"))),
        ("spk.en", torch.zeros_like(voice.speaker)),
        ("spk.en", voice.speaker.half()),
    ):
        with pytest.raises(ValueError):
            VoicePrompt.from_baked_payload(save({**tensors, name: invalid}))


def test_baked_profile_keys_require_their_approved_bytes(voice_profiles, tmp_path, monkeypatch):
    pytest.importorskip("safetensors")
    from safetensors.torch import save

    paths, hashes = {}, {}
    for name, voice in voice_profiles.items():
        payload = save({"prompt_mu.en": voice.mu, "prompt_mel.en": voice.mel, "spk.en": voice.speaker})
        paths[name] = tmp_path / f"{name}.safetensors"
        paths[name].write_bytes(payload)
        hashes[name] = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(sophon_voice_profiles, "_APPROVED_PROFILES", hashes)
    assert sophon_voice_profiles._load_profiles(paths).keys() == hashes.keys()
    with pytest.raises(ValueError, match="SHA-256 mismatch for synthetic_a"):
        sophon_voice_profiles._load_profiles({"synthetic_a": paths["synthetic_b"], "synthetic_b": paths["synthetic_a"]})


def test_aba_requests_keep_their_prompts_out_of_both_stock_caches(voice_profiles, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setitem(globals(), "_PS", {})
    monkeypatch.setitem(globals(), "_PKV", {})

    class Stream:
        def __init__(self, decoder, mu, mel, speaker, *, ch, left, nt, cfg):
            self.decoder, self.mur, self.mr, self.spk = decoder, mu, mel, speaker
            self.ch, self.left, self.nt, self.cfg = ch, left, nt, cfg
            self.pstates = _PS.setdefault(mu.data_ptr(), [mu.clone()])
            self.chunks = []

    @torch.no_grad()
    def prompt_kv(stream):
        assert not torch.is_grad_enabled()
        stream.pkv = _PKV.setdefault(id(stream.pstates), [stream.spk.clone()])

    class Core:
        def __init__(self):
            self.dec = object()
            self.stock_mu = torch.zeros(1, 80, 216)
            self.stock_mel = torch.zeros_like(self.stock_mu)
            self.stock_speaker = torch.zeros(1, 80)
            self.projections = []

        def renderer(self):
            return SimpleNamespace(v2=Stream(
                self.dec, self.stock_mu, self.stock_mel, self.stock_speaker, ch=16, left=12, nt=2, cfg=0.5,
            ))

        def aff(self, speaker):
            self.projections.append(speaker)
            return speaker[:, :80]

    class StockSession:
        def __init__(self, core, lang, voice, emit):
            self.c = core

        def refresh(self, core, j, curj):
            assert core is self.c
            self.R.v2.chunks.append((j, curj))
            return self.R.v2

    core = Core()
    warmed_stream = core.renderer().v2
    prompt_kv(warmed_stream)
    stock_prompt_key = core.stock_mu.data_ptr()
    stock_kv_key = id(warmed_stream.pstates)
    ProfiledSession = _session_class(StockSession, voice_profiles, prompt_kv)

    def start(voice):
        session = ProfiledSession(core, "en", voice, lambda pcm: None)
        session.R = core.renderer()
        original_stream = session.R.v2
        stream = session.refresh(core, 0, 0)
        assert session.R.v2 is stream and stream.decoder is core.dec
        assert (stream.ch, stream.left, stream.nt, stream.cfg) == (16, 12, 2, 0.5)
        assert session.refresh(core, 0, 1) is stream
        return stream, original_stream

    first, first_stock = start("synthetic_a")
    other, _ = start("synthetic_b")
    again, _ = start("synthetic_a")
    stock, last_stock = start("brand_en")
    assert first is not first_stock and stock is last_stock
    assert len({stream.mur.data_ptr() for stream in (first, other, again)}) == 3
    assert len({stream.mr.data_ptr() for stream in (first, other, again)}) == 3
    assert len({stream.spk.data_ptr() for stream in (first, other, again)}) == 3
    assert torch.equal(first.mur, again.mur) and not torch.equal(first.mur, other.mur)
    assert torch.equal(first.spk, again.spk) and not torch.equal(first.spk, other.spk)
    assert len({id(stream.pstates) for stream in (first, other, again)}) == 3
    assert len({id(stream.pkv) for stream in (first, other, again)}) == 3
    assert torch.equal(first.pstates[0], again.pstates[0])
    assert torch.equal(first.pkv[0], again.pkv[0]) and not torch.equal(first.pkv[0], other.pkv[0])
    assert first.chunks == other.chunks == again.chunks == [(0, 0), (0, 1)]
    assert first.chunks is not again.chunks and again.chunks is not other.chunks
    assert len(core.projections) == 3
    assert stock.mur is core.stock_mu and not bool(stock.mur.any())
    assert _PS.keys() == {stock_prompt_key} and _PS[stock_prompt_key] is stock.pstates
    assert _PKV.keys() == {stock_kv_key} and _PKV[stock_kv_key] is warmed_stream.pkv


def test_voice_selection_is_acknowledged_before_pcm_and_rejects_unknown_profiles(voice_profiles):
    aiohttp = pytest.importorskip("aiohttp")
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    ProfiledWebSocket = _websocket_class(web.WebSocketResponse, voice_profiles)

    async def mock_worker(request):
        socket = ProfiledWebSocket()
        await socket.prepare(request)
        async for message in socket:
            if message.type == aiohttp.WSMsgType.TEXT:
                await socket.send_bytes(b"\x01\x00")
        return socket

    async def check():
        app = web.Application()
        app.router.add_get("/tts", mock_worker)
        async with TestClient(TestServer(app)) as client:
            for name in ("synthetic_a", "synthetic_b", "synthetic_a"):
                async with client.ws_connect("/tts") as socket:
                    await socket.send_json({"type": "start", "lang": "en", "voice": name})
                    assert await socket.receive_json(timeout=1) == {
                        "type": "voice.ready", "voice": name, "language": "en",
                    }
                    assert await socket.receive_bytes(timeout=1) == b"\x01\x00"
            async with client.ws_connect("/tts") as socket:
                await socket.send_json({"type": "start", "lang": "en", "voice": "brand_en"})
                assert await socket.receive_bytes(timeout=1) == b"\x01\x00"
            async with client.ws_connect("/tts") as socket:
                await socket.send_json({"type": "start", "lang": "en", "voice": "unrecognized"})
                error = await socket.receive_json(timeout=1)
                assert error["type"] == "error" and error["code"] == "invalid_voice"
                closed = await socket.receive(timeout=1)
                assert closed.type == aiohttp.WSMsgType.CLOSE
                assert closed.data == aiohttp.WSCloseCode.POLICY_VIOLATION

    asyncio.run(check())
