"""Optional A100 board power and resident process VRAM measurements."""

from __future__ import annotations

import subprocess
import threading
import time


class GPUTrial:
    def __init__(self, uuid: str, pid: int) -> None:
        self.uuid, self.pid = uuid, pid
        self.samples: list[tuple[float, float]] = []
        self.memory: list[int] = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=2)

    def _query(self, fields: str) -> list[str]:
        result = subprocess.run(
            ["nvidia-smi", f"--id={self.uuid}", fields, "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=2,
        )
        return result.stdout.splitlines()

    def _sample(self):
        while not self.stop.is_set():
            try:
                watts = float(self._query("--query-gpu=power.draw")[0])
                self.samples.append((time.monotonic(), watts))
                for item in self._query("--query-compute-apps=pid,used_gpu_memory"):
                    raw_pid, used_mib = item.split(",")
                    if int(raw_pid) == self.pid:
                        self.memory.append(int(used_mib) * 1024 * 1024)
            except (OSError, subprocess.SubprocessError, IndexError, ValueError):
                pass
            self.stop.wait(0.25)

    def result(self):
        return {
            "sampled_board_energy_joules": sum(
                (right[0] - left[0]) * (left[1] + right[1]) / 2
                for left, right in zip(self.samples, self.samples[1:])
            ) if len(self.samples) > 1 else None,
            "sampled_peak_resident_vram_bytes": max(self.memory, default=None),
            "power_samples": len(self.samples),
            "scope": "whole board after warm load, including co-tenants",
        }
