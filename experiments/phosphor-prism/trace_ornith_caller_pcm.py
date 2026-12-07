"""Record the exact frames entering the stock Ornith voice client during a scoped replay."""

from pathlib import Path
from struct import Struct
import sys
from time import monotonic_ns


CALLER_FRAME = Struct("<QQ640s")


def main():
    from sophon_harness.cli import main as harness_main
    from sophon_harness.duplex_voice import DuplexVoice

    output = Path(sys.argv.pop(1))
    feed = DuplexVoice.feed
    with output.open("xb", buffering=0) as stream:
        def trace(self, sequence, pcm):
            if len(pcm) != 640:
                raise ValueError("expected a complete 20 ms caller PCM frame")
            stream.write(CALLER_FRAME.pack(sequence, monotonic_ns(), pcm))
            return feed(self, sequence, pcm)

        DuplexVoice.feed = trace
        try:
            harness_main()
        finally:
            DuplexVoice.feed = feed


if __name__ == "__main__":
    main()
