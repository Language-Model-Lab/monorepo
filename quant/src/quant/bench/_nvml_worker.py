"""NVML sampling loop, run as a standalone script in its own process (see telemetry.TelemetrySampler).

It imports nothing from the quant package, so it starts fast and never competes with the benchmark for the
Python GIL. One CSV line per sample: monotonic time, SM MHz, memory MHz, temperature C, power W, clock-event
reasons bitmask, and the median observed CPU policy frequency if available.
"""

import sys
import time
from pathlib import Path
from statistics import median

import pynvml


def main() -> None:
    out_path, interval_ms, uuid = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    interval = interval_ms / 1000
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
    policies = list(Path("/sys/devices/system/cpu/cpufreq").glob("policy*/scaling_cur_freq"))
    pynvml.nvmlDeviceGetPowerUsage(handle)  # the first power reading after init can be invalid
    with open(out_path, "w", buffering=1) as f:
        while True:
            t = time.monotonic()
            cpu = []
            for path in policies:
                try:
                    cpu.append(int(path.read_text()) / 1000)
                except (OSError, ValueError):
                    continue
            f.write(
                f"{t:.6f},"
                f"{pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)},"
                f"{pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)},"
                f"{pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)},"
                f"{pynvml.nvmlDeviceGetPowerUsage(handle) / 1000:.3f},"
                f"{pynvml.nvmlDeviceGetCurrentClocksEventReasons(handle)},"
                f"{median(cpu) if cpu else ''}\n"
            )
            time.sleep(max(0.0, interval - (time.monotonic() - t)))


if __name__ == "__main__":
    main()
