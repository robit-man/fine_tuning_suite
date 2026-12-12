from importlib import util
from pathlib import Path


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
