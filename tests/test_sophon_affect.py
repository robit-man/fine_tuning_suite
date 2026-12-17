import json

import pytest

from training_suite.sophon_affect import AffectCue, AffectProfile, GRADES, STYLES, acoustic_controls, split_affect


def profile(tmp_path):
    path = tmp_path / "affect-controls.json"
    policy = {
        "harmonic_contrast": True, "prosody_modulation": True,
        "maximum_mel_shift_db": 3., "low_frequency_flat_hz": 1200.,
        "low_frequency_cutoff_hz": 2500., "activity_floor": -5.,
    }
    commands = {style: {grade: [1., -.5, .2, .1] for grade in GRADES} for style in STYLES}
    path.write_text(json.dumps({"policy": policy, "commands": commands}))
    return AffectProfile.load(path)


def test_affect_controls_are_causal_in_the_native_mel_clock(tmp_path):
    torch = pytest.importorskip("torch")
    torch.manual_seed(20)
    mel = torch.randn(1, 80, 48) - 3.
    cue = AffectCue("whisper", "light")
    learned = profile(tmp_path)
    left, left_commands = acoustic_controls(mel[..., :16], cue, learned)
    full, full_commands = acoustic_controls(mel, cue, learned)
    assert torch.allclose(left, full[..., :16], atol=1e-6, rtol=0)
    assert torch.allclose(left_commands, full_commands[:16], atol=1e-6, rtol=0)
    assert full.shape == mel.shape and not torch.equal(full, mel)


def test_leading_delivery_control_exposes_only_spoken_content():
    cue, text = split_affect("[affect=teasing:strong] [laughter] Hello.")
    assert cue == AffectCue("teasing", "strong")
    assert text == "[laughter] Hello."
    assert split_affect("Hello.") == (None, "Hello.")


def test_worker_acknowledges_and_scopes_affect_before_text(tmp_path):
    import asyncio
    import json
    from aiohttp import web, WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from training_suite.sophon_voice_profiles import _websocket_class

    selected = []

    async def worker(request):
        socket = _websocket_class(web.WebSocketResponse, {}, profile(tmp_path))()
        await socket.prepare(request)
        async for message in socket:
            if message.type == WSMsgType.TEXT:
                selected.append(json.loads(message.data)["voice"])
                await socket.send_bytes(b"\x00\x00")
        return socket

    async def check():
        app = web.Application()
        app.router.add_get("/tts", worker)
        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/tts") as socket:
                await socket.send_json({"type": "start", "lang": "en", "voice": "brand_en",
                                        "affect": {"style": "sly", "grade": "light"}})
                assert await socket.receive_json(timeout=1) == {"type": "affect.ready", "style": "sly", "grade": "light"}
                assert await socket.receive_bytes(timeout=1) == b"\x00\x00"
            async with client.ws_connect("/tts") as socket:
                await socket.send_json({"type": "start", "lang": "en", "voice": "brand_en"})
                assert await socket.receive_bytes(timeout=1) == b"\x00\x00"
    asyncio.run(check())
    assert selected == ["brand_en\x1fsly\x1flight", "brand_en"]
