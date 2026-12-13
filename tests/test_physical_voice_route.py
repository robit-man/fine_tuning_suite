from importlib import util
from pathlib import Path


def test_playback_bracket_requires_fresh_samples_in_one_uninterrupted_period(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(path))
    from score_acoustic_playback_timing import playback_bracket

    queries = [
        {"playback_usec": 100, "request_ns": 1000, "observed_ns": 1300, "playing": 1, "underflows": 0},
        {"playback_usec": 200, "request_ns": 1500, "observed_ns": 1800, "playing": 1, "underflows": 0},
    ]
    result = playback_bracket(queries, 150)
    assert result["query_bracket_ns"] == [1000, 1800]
    assert result["estimate_ns"] == 1400
    assert playback_bracket(queries, 250) is None
    queries[1]["underflows"] = 1
    assert playback_bracket(queries, 150) is None


def test_voice_route_requires_a_hardware_endpoint_and_the_requested_client_link():
    path = Path(__file__).resolve().parents[1] / "experiments/sophon-voice/check_physical_voice_route.py"
    spec = util.spec_from_file_location("physical_voice_route", path)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)

    hardware = {"name": "alsa_input.usb-test", "index": 4, "state": "RUNNING", "active_port": "microphone",
                "properties": {"device.api": "alsa"}, "monitor_of_sink": "n/a",
                "ports": [{"name": "microphone", "availability": "available"}]}
    monitor = {**hardware, "name": "alsa_output.usb-test.monitor", "index": 5, "monitor_of_sink": 12}
    virtual = {**hardware, "name": "virtual", "index": 6, "properties": {"node.virtual": "true", "device.api": "alsa"}}
    nodes = [hardware, monitor, virtual]
    target = module.endpoint(nodes, hardware["name"])

    assert module.classify(module.endpoint(nodes, monitor["name"]), []) == "monitor"
    assert module.classify(module.endpoint(nodes, virtual["name"]), []) == "virtual"
    assert module.classify(target, []) == "hardware_present"
    streams = [{"index": 52, "source": 4, "corked": False, "properties": {"application.process.id": "127"}},
               {"index": 67, "source": 6, "corked": False, "properties": {"application.process.id": "283"}}]
    assert module.classify(target, module.client_links(streams, {"127"}, "source")) == "client_connected"
    assert module.classify(target, module.client_links(streams, {"283"}, "source")) == "client_uses_different_endpoint"
    assert module.classify({**target, "active_port_availability": "not available"}, []) == "hardware_port_unavailable"


def test_playback_matching_ignores_fft_roundoff_in_silent_windows(monkeypatch):
    import numpy as np

    path = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(path))
    from score_acoustic_playback_timing import best_match, normalized_correlation

    template = np.random.default_rng(19).normal(size=768) * 100_000
    start = 1400
    observed = np.pad(template, (start, 9500))
    correlations = normalized_correlation(observed, template)
    assert np.all(correlations[start + len(template):] == 0)
    match, strength = best_match(observed, template, 0, len(observed), True)
    assert match == start
    assert 0.999999 <= strength <= 1.0
