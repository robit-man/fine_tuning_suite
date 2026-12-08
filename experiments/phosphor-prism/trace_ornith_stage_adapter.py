"""Use the parent for acoustic perception in an isolated deployed-client replay."""

from contextvars import ContextVar
import json
from pathlib import Path
import sys
from time import monotonic_ns

from trace_ornith_caller_pcm import main as capture_client


def stage_backplane(base, adapter_id, trace):
    perceiving = ContextVar("ornith_acoustic_perception", default=False)

    class StageBackplane(base):
        def _recognize(self, pcm):
            guard = perceiving.set(True)
            try:
                return super()._recognize(pcm)
            finally:
                perceiving.reset(guard)

        def _chat(self, messages, **options):
            if "lora" in options:
                raise ValueError("the replay already controls the decoder adapter")
            acoustic = perceiving.get()
            scale = 0.0 if acoustic else 1.0
            # A nonempty list with scale zero overrides the server's global setting.
            settings = [{"id": adapter_id, "scale": scale}]
            trace.write(json.dumps({"stage": "perception" if acoustic else "decision", "lora": settings,
                                    "monotonic_ns": monotonic_ns()}) + "\n")
            return super()._chat(messages, lora=settings, **options)

    return StageBackplane


def main():
    from sophon_harness import ornith

    pcm_path = Path(sys.argv[1])
    adapter_id = int(sys.argv.pop(2))
    if adapter_id < 0:
        raise ValueError("the decoder adapter ID must be nonnegative")
    original = ornith.OrnithBackplane
    with pcm_path.with_name("stage-adapter.jsonl").open("x", buffering=1) as trace:
        ornith.OrnithBackplane = stage_backplane(original, adapter_id, trace)
        try:
            capture_client()
        finally:
            ornith.OrnithBackplane = original


if __name__ == "__main__":
    main()
