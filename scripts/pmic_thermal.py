"""Sample Raspberry Pi PMIC rails and thermal state; never label rail sums board power."""

from __future__ import annotations

import json
import math
import re
import resource
import subprocess
import threading
import time
from pathlib import Path

ADC = re.compile(r"^\s*(\S+)\s+(current|volt)\(\d+\)=([+\-\d.eE]+)(A|V)\s*$")


def parse_pmic(output: str) -> dict:
    """Pair only measured output-rail current/voltage; supply voltage has no input current."""
    channels = {}
    for line in output.splitlines():
        match = ADC.match(line)
        if match:
            name, kind, value, unit = match.groups()
            number = float(value)
            if not math.isfinite(number) or number < 0:
                raise ValueError(f"invalid PMIC reading for {name}")
            if (kind, unit) not in {("current", "A"), ("volt", "V")}:
                raise ValueError("PMIC unit mismatch")
            channels[name] = number
    rails = {
        name[:-2]: value * channels[name[:-2] + "_V"]
        for name, value in channels.items()
        if name.endswith("_A") and name[:-2] + "_V" in channels
    }
    if not {"VDD_CORE", "0V8_SW", "1V1_SYS"}.issubset(rails) or "EXT5V_V" not in channels:
        raise ValueError("missing required PMIC channels")
    return {
        "channels": channels,
        "rail_watts": rails,
        "monitored_rail_watts": sum(rails.values()),
        "supply_voltage": channels["EXT5V_V"],
    }


def integrate(
    samples: list[dict], begin_ns: int, end_ns: int, field="monitored_rail_watts", max_gap_seconds: float = 2.0
) -> float:
    """Trapezoid-integrate with interpolated boundaries and explicit coverage/gap gates."""
    if end_ns <= begin_ns or len(samples) < 2:
        raise ValueError("invalid integration window")
    points = [(s["monotonic_ns"], float(s[field])) for s in samples]
    if points[0][0] > begin_ns or points[-1][0] < end_ns:
        raise ValueError("sensor samples do not bracket energy window")
    total = 0.0
    for (t0, p0), (t1, p1) in zip(points, points[1:]):
        if t1 <= t0 or not all(math.isfinite(p) for p in (p0, p1)):
            raise ValueError("unordered or nonfinite sensor samples")
        lo, hi = max(t0, begin_ns), min(t1, end_ns)
        if hi <= lo:
            continue
        if (t1 - t0) / 1e9 > max_gap_seconds:
            raise ValueError("sensor gap exceeds integration limit")
        left = p0 + (p1 - p0) * (lo - t0) / (t1 - t0)
        right = p0 + (p1 - p0) * (hi - t0) / (t1 - t0)
        total += (left + right) * 0.5 * (hi - lo) / 1e9
    return total


def command(*args: str) -> str:
    """Read a bounded firmware command, propagating errors rather than missing samples."""
    return subprocess.run(args, text=True, capture_output=True, timeout=5, check=True).stdout.strip()


class Sampler:
    """Log durable readings in a background thread and retain sampling overhead."""

    def __init__(self, path: Path, interval: float = 0.5):
        """Set a fixed cadence; timestamps use ADC-read midpoints."""
        self.path, self.interval = path, interval
        self.samples = []
        self.error = None
        self.stop_event = threading.Event()
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._run, name="pmic-sampler", daemon=True)
        self.fan = next(
            (p.parent for p in Path("/sys/class/hwmon").glob("hwmon*/name") if p.read_text().strip() == "pwmfan"), None
        )

    def _run(self):
        thread_start = time.thread_time_ns()
        child_start = resource.getrusage(resource.RUSAGE_CHILDREN)
        started = time.monotonic_ns()
        next_sample = time.monotonic()
        clocks = {}
        try:
            with self.path.open("w") as stream:
                while not self.stop_event.is_set():
                    read_begin = time.monotonic_ns()
                    raw = command("vcgencmd", "pmic_read_adc")
                    read_end = time.monotonic_ns()
                    sample = {
                        **parse_pmic(raw),
                        "monotonic_ns": (read_begin + read_end) // 2,
                        "adc_begin_ns": read_begin,
                        "adc_end_ns": read_end,
                        "temperature_c": int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000,
                        "throttled": int(command("vcgencmd", "get_throttled").split("=")[1], 16),
                    }
                    if sample["throttled"] & 1:
                        raise RuntimeError("new active undervoltage during sampling")
                    if len(self.samples) % 2 == 0:
                        for clock in ("arm", "v3d"):
                            clocks[clock + "_hz"] = int(command("vcgencmd", "measure_clock", clock).split("=")[1])
                        clocks["observed_ns"] = time.monotonic_ns()
                    sample["clocks"] = dict(clocks)
                    if self.fan is not None:
                        sample["fan"] = {
                            n: int((self.fan / n).read_text())
                            for n in ("fan1_input", "pwm1", "pwm1_enable")
                            if (self.fan / n).exists()
                        }
                    sample["sensor_read_ns"] = time.monotonic_ns() - read_begin
                    self.samples.append(sample)
                    stream.write(json.dumps(sample) + "\n")
                    stream.flush()
                    self.ready.set()
                    next_sample += self.interval
                    self.stop_event.wait(max(0, next_sample - time.monotonic()))
        except Exception as error:
            self.error = str(error)
            self.ready.set()
        finally:
            child_end = resource.getrusage(resource.RUSAGE_CHILDREN)
            self.overhead = {
                "elapsed_ns": time.monotonic_ns() - started,
                "thread_cpu_ns": time.thread_time_ns() - thread_start,
                "firmware_children_cpu_seconds": (
                    child_end.ru_utime + child_end.ru_stime - child_start.ru_utime - child_start.ru_stime
                ),
                "samples": len(self.samples),
            }

    def __enter__(self):
        """Wait for a first reading so later energy windows have a left bracket."""
        self.thread.start()
        if not self.ready.wait(10) or self.error:
            raise RuntimeError(self.error or "sampler did not start")
        return self

    def check(self):
        """Propagate asynchronous sensor failure to the workload."""
        if self.error:
            raise RuntimeError(self.error)

    def __exit__(self, *exc):
        """Stop after collecting the caller's explicitly requested final bracket."""
        self.stop_event.set()
        self.thread.join(timeout=10)
        self.check()
