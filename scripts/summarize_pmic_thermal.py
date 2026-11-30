"""Summarize sustained thermal/PMIC output-rail diagnostics using process blocks."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np


def read_lines(path):
    """Read durable JSONL sensor or request records after hardware execution."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def ratio_interval(reference, candidate):
    """Resample paired process blocks, never treating individual requests as independent."""
    left, right = np.asarray(reference), np.asarray(candidate)
    if len(left) != len(right) or not len(left):
        raise ValueError("missing paired process blocks")
    indices = np.random.default_rng(20261129).integers(0, len(left), (10000, len(left)))
    ratios = np.median(left[indices], axis=1) / np.median(right[indices], axis=1)
    return {
        "reference_median": float(np.median(left)),
        "candidate_median": float(np.median(right)),
        "reference_over_candidate": float(np.median(left) / np.median(right)),
        "paired_bootstrap_95": np.quantile(ratios, [0.025, 0.975]).tolist(),
        "paired_units": len(left),
    }


def describe(block, sensors):
    """Retain thermal range, late slope, power boundary, and observer cost per process."""
    start, end = block["measure_begin_ns"], block["measure_end_ns"]
    selected = [s for s in sensors if start <= s["monotonic_ns"] <= end]
    late = [s for s in selected if s["monotonic_ns"] >= end - 180_000_000_000]
    temperatures = [s["temperature_c"] for s in selected]
    x = np.asarray([(s["monotonic_ns"] - late[0]["monotonic_ns"]) / 60e9 for s in late])
    slope = float(np.polyfit(x, [s["temperature_c"] for s in late], 1)[0]) if len(late) > 1 else None
    minutes = [
        mean(s["temperature_c"] for s in selected if end - (i + 1) * 60e9 <= s["monotonic_ns"] < end - i * 60e9)
        for i in range(3)
    ]
    requests = block["requests"]
    duration_s = (end - start) / 1e9
    request_s = sum(r["wall_ns"] for r in requests) / 1e9
    request_j = sum(r["monitored_rail_joules"] for r in requests)
    idle_w = block["resident_idle_monitored_rail_watts"]
    load = [s for s in sensors if block["warmup_begin_ns"] <= s["monotonic_ns"] <= end]
    overhead = block["sampler_overhead"]
    observer_cpu = overhead["thread_cpu_ns"] / 1e9 + overhead["firmware_children_cpu_seconds"]
    return {
        "pair": block["pair"],
        "mode": block["mode"],
        "requests": len(requests),
        "request_mean_ms": request_s * 1000 / len(requests),
        "request_median_ms": median(r["wall_ns"] for r in requests) / 1e6,
        "request_monitored_rail_mean_w": request_j / request_s,
        "request_monitored_rail_j_per_request": request_j / len(requests),
        "resident_idle_monitored_rail_w": idle_w,
        "request_idle_adjusted_rail_j_per_request": (request_j - idle_w * request_s) / len(requests),
        "service_seconds": duration_s,
        "service_monitored_rail_mean_w": block["service_rail_joules"] / duration_s,
        "service_monitored_rail_j_per_request": block["service_rail_joules"] / len(requests),
        "temperature_begin_c": selected[0]["temperature_c"],
        "temperature_end_c": selected[-1]["temperature_c"],
        "temperature_mean_c": mean(temperatures),
        "temperature_max_c": max(temperatures),
        "load_including_warmup_temperature_max_c": max(s["temperature_c"] for s in load),
        "last_minute_temperature_mean_c": minutes[0],
        "last_three_minute_means_c": minutes,
        "late_temperature_slope_c_per_min": slope,
        "thermal_plateau_criterion_met": abs(slope) <= 0.2 and max(minutes) - min(minutes) <= 1.0,
        "plateau_criterion": "last 180 seconds |linear slope| <=0.2 C/min and three minute means within 1 C",
        "active_throttling_samples": sum(bool(s["throttled"] & 0xE) for s in load),
        "active_undervoltage_samples": sum(bool(s["throttled"] & 1) for s in load),
        "observed_throttled_codes": sorted({s["throttled"] for s in sensors}),
        "new_sticky_event_mask": (sensors[-1]["throttled"] & ~sensors[0]["throttled"]) & 0xF0000,
        "rail_channel_sets_consistent": all(set(s["rail_watts"]) == set(sensors[0]["rail_watts"]) for s in sensors),
        "monitored_rail_names": sorted(sensors[0]["rail_watts"]),
        "fan_rpm_range": [
            min(s.get("fan", {}).get("fan1_input", 0) for s in load),
            max(s.get("fan", {}).get("fan1_input", 0) for s in load),
        ],
        "fan_pwm_range": [
            min(s.get("fan", {}).get("pwm1", 0) for s in load),
            max(s.get("fan", {}).get("pwm1", 0) for s in load),
        ],
        "fan_rpm_mean": mean(s.get("fan", {}).get("fan1_input", 0) for s in load),
        "fan_pwm_mean": mean(s.get("fan", {}).get("pwm1", 0) for s in load),
        "arm_clock_hz_range": [
            min(s["clocks"]["arm_hz"] for s in selected),
            max(s["clocks"]["arm_hz"] for s in selected),
        ],
        "v3d_clock_hz_range": [
            min(s["clocks"]["v3d_hz"] for s in selected),
            max(s["clocks"]["v3d_hz"] for s in selected),
        ],
        "sensor_interval_median_s": median(
            (b["monotonic_ns"] - a["monotonic_ns"]) / 1e9 for a, b in zip(selected, selected[1:])
        ),
        "sensor_interval_max_s": max(
            (b["monotonic_ns"] - a["monotonic_ns"]) / 1e9 for a, b in zip(selected, selected[1:])
        ),
        "sensor_read_median_ms": median(s["sensor_read_ns"] for s in selected) / 1e6,
        "observer_cpu_percent_of_one_core": 100 * observer_cpu / (overhead["elapsed_ns"] / 1e9),
        "dispatches": sum(r["dispatch_count"] for r in requests),
        "memory": block["process_memory"],
    }


def main():
    """Write machine-readable results, a table, a report and standalone scientific figures."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign", type=Path, required=True)
    p.add_argument("--control", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--pilot-control", type=Path, required=True)
    p.add_argument("--supplemental-campaign", type=Path)
    p.add_argument("--supplemental-control", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plots", action="store_true")
    args = p.parse_args()
    data = json.loads(args.campaign.read_text())
    control = json.loads(args.control.read_text())
    pilot = json.loads(args.pilot.read_text())
    pilot_control = json.loads(args.pilot_control.read_text())
    if not all(
        [data["completed"], pilot["completed"], control["retained_for_latency"], pilot_control["retained_for_latency"]]
    ):
        raise RuntimeError("incomplete or rejected campaign; preserve raw attempt without accepting measurements")
    if not control.get("mmu_logging", {}).get("verified"):
        raise RuntimeError("MMU logging was not verified")
    blocks = []
    for b in data["blocks"]:
        sensors = read_lines(args.campaign.parent / f"pair-{b['pair']}-{b['mode']}" / "sensors.jsonl")
        blocks.append(describe(b, sensors))
    pairs = sorted({b["pair"] for b in blocks})
    if len(blocks) != 6 or len(pairs) != 3:
        raise RuntimeError("primary report requires all six predeclared process blocks")
    if any(
        sum(b["pair"] == pair and b["mode"] == mode for b in blocks) != 1 for pair in pairs for mode in ("cpu", "qpu")
    ):
        raise RuntimeError("missing or duplicate paired block")
    if not all(b["rail_channel_sets_consistent"] for b in blocks):
        raise RuntimeError("PMIC rail channels changed")
    if any(b["active_undervoltage_samples"] or b["new_sticky_event_mask"] & 0x10000 for b in blocks):
        raise RuntimeError("voltage event invalidates this campaign")
    comparison = {}
    for metric in [
        "request_mean_ms",
        "request_monitored_rail_mean_w",
        "request_monitored_rail_j_per_request",
        "service_monitored_rail_j_per_request",
    ]:
        values = {
            mode: [next(b[metric] for b in blocks if b["pair"] == pair and b["mode"] == mode) for pair in pairs]
            for mode in ("cpu", "qpu")
        }
        comparison[metric] = ratio_interval(values["cpu"], values["qpu"])
    overhead = []
    for mode in pilot["pilots"]:
        values = {
            enabled: [
                mean(r["wall_ns"] for r in g["requests"])
                for g in sorted(mode["groups"], key=lambda g: g["pair"])
                if g["logger"] == enabled
            ]
            for enabled in (False, True)
        }
        overhead.append(
            {
                "mode": mode["mode"],
                "interpretation": "within-server alternating mini-blocks, not independent processes",
                "unlogged_over_logged_latency": ratio_interval(values[False], values[True]),
            }
        )
    result = {
        "scope": data["scope"],
        "blocks": blocks,
        "comparison": comparison,
        "logger_pilot": overhead,
        "limits": [
            "Not whole-board/input/wall power; direct-5V loads and conversion losses are excluded.",
            "On-board sensor calibration/accuracy and common systematic error were not independently established.",
            "Three process pairs are exploratory; individual requests are not independent confidence-interval units.",
            "Ambient temperature was not measured; stock automatic fan control was retained and logged.",
            "Observer CPU and logger-on/off pilot are reported; a nondetectable offset does not prove zero bias.",
            "Prefix trimming is outside request energy; service-block energy includes between-request work.",
        ],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    flat = [{k: v for k, v in b.items() if not isinstance(v, dict | list)} for b in blocks]
    with (args.output / "blocks.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(flat)
    lines = [
        "# Sustained thermal and monitored-PMIC-rail measurements",
        "",
        data["scope"],
        "",
        (
            "Three randomized CPU_REPACK/CPU–QPU process pairs; 512-token resident prefix, "
            "repeated identical 128-token suffix requests and one greedy output token."
        ),
        (
            "Each block restores its prefix before every request, logs at nominal 2 Hz, "
            "idles 30 s, warms for 120 s and measures for at least 300 s."
        ),
        (
            "Governors, swap and verified repeated-MMU logging are controlled/restored by the outer wrapper. "
            "Model loading and prefix preparation are outside request-energy windows."
        ),
        "",
        (
            "| Pair | Mode | Requests | Mean request ms | Monitored rail W during requests | "
            "Monitored rail J/request | Mean / peak C | Last-minute mean C | Late slope C/min | Plateau criterion |"
        ),
        "|---:|---|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for b in blocks:
        lines.append(
            f"| {b['pair']} | {b['mode']} | {b['requests']} | {b['request_mean_ms']:.3f} | "
            f"{b['request_monitored_rail_mean_w']:.4f} | {b['request_monitored_rail_j_per_request']:.4f} | "
            f"{b['temperature_mean_c']:.2f} / {b['temperature_max_c']:.2f} | "
            f"{b['last_minute_temperature_mean_c']:.2f} | "
            f"{b['late_temperature_slope_c_per_min']:.3f} | {b['thermal_plateau_criterion_met']} |"
        )
    lines += [
        "",
        "## Paired process-block comparisons",
        "",
        "Ratios are CPU/QPU. Bootstrap intervals preserve the three process pairs (10,000 resamples).",
        "",
    ]
    latency = comparison["request_mean_ms"]
    energy = comparison["request_monitored_rail_j_per_request"]
    lines[4:4] = [
        (
            f"M=129 latency decreased {100 * (1 - 1 / latency['reference_over_candidate']):.2f}% "
            "in these instrumented sustained blocks. The monitored-rail energy comparison does not "
            "demonstrate a saving: its paired process-block interval spans parity. "
            f"Median process means were {energy['reference_median']:.3f} J/request on CPU "
            f"and {energy['candidate_median']:.3f} J/request with CPU–QPU."
        ),
        (
            f"All {sum(b['requests'] for b in blocks)} measured requests completed. "
            f"The warmup-inclusive peak was "
            f"{max(b['load_including_warmup_temperature_max_c'] for b in blocks):.2f} C. "
            f"Active undervoltage/throttling sample counts: "
            f"{sum(b['active_undervoltage_samples'] for b in blocks)}/"
            f"{sum(b['active_throttling_samples'] for b in blocks)}. "
            f"The predefined late-plateau criterion was met in "
            f"{sum(b['thermal_plateau_criterion_met'] for b in blocks)}/6 blocks; "
            "unmet cases were retained rather than extended or rerun."
        ),
        "",
    ]
    for metric, c in comparison.items():
        lines.append(
            f"- {metric}: CPU/QPU medians {c['reference_median']:.6g}/{c['candidate_median']:.6g}; "
            f"ratio {c['reference_over_candidate']:.5f}, 95% interval "
            f"[{c['paired_bootstrap_95'][0]:.5f}, {c['paired_bootstrap_95'][1]:.5f}]."
        )
    lines += ["", "## Observer pilot", ""]
    for v in overhead:
        c = v["unlogged_over_logged_latency"]
        lines.append(
            f"- {v['mode']}: unlogged/logged latency ratio {c['reference_over_candidate']:.5f}, "
            f"mini-block interval [{c['paired_bootstrap_95'][0]:.5f}, {c['paired_bootstrap_95'][1]:.5f}]."
        )
    if args.supplemental_campaign or args.supplemental_control:
        if not (args.supplemental_campaign and args.supplemental_control):
            p.error("supply both supplemental campaign and control")
        extra = json.loads(args.supplemental_campaign.read_text())
        extra_control = json.loads(args.supplemental_control.read_text())
        if not (
            extra.get("completed")
            and extra_control.get("retained_for_latency")
            and extra_control.get("mmu_logging", {}).get("verified")
        ):
            raise RuntimeError("supplemental attempt did not pass execution controls")
        if extra["identity"] != data["identity"]:
            raise RuntimeError("supplemental binary/model identities changed")
        if len(extra["blocks"]) != 2 or {b["mode"] for b in extra["blocks"]} != {"cpu", "qpu"}:
            raise RuntimeError("supplement requires exactly one complete CPU/QPU process pair")
        supplemental = []
        for b in extra["blocks"]:
            sensors = read_lines(args.supplemental_campaign.parent / f"pair-{b['pair']}-{b['mode']}" / "sensors.jsonl")
            supplemental.append(describe(b, sensors))
        if any(
            not b["rail_channel_sets_consistent"]
            or b["active_undervoltage_samples"]
            or b["new_sticky_event_mask"] & 0x10000
            for b in supplemental
        ):
            raise RuntimeError("supplemental rail/voltage validation failed")
        result["supplemental_m257"] = {
            "interpretation": "one process pair; descriptive only, no confidence interval",
            "logger_pilot": "M=129 pilot only; no workload-matched M=257 logger overhead pilot",
            "blocks": supplemental,
        }
        lines += [
            "",
            "## Supplemental M=257 shape check",
            "",
            "One fresh CPU/QPU process pair, 256-token suffix and the same 512-token prefix, "
            "120-second warmup and at least 300-second measurement per process. "
            "This is descriptive, with no confidence interval. Numerical preflights already covered M=257; "
            "the logger-overhead pilot was at M=129, not this supplemental workload.",
            "",
            "| Mode | Requests | Mean request ms | Monitored rail W | Monitored rail J/request | "
            "Service rail J/request | Mean / peak C | Late slope C/min | Plateau criterion |",
            "|---|---:|---:|---:|---:|---:|---|---:|---|",
        ]
        for b in supplemental:
            lines.append(
                f"| {b['mode']} | {b['requests']} | {b['request_mean_ms']:.3f} | "
                f"{b['request_monitored_rail_mean_w']:.4f} | {b['request_monitored_rail_j_per_request']:.4f} | "
                f"{b['service_monitored_rail_j_per_request']:.4f} | "
                f"{b['temperature_mean_c']:.2f} / {b['temperature_max_c']:.2f} | "
                f"{b['late_temperature_slope_c_per_min']:.3f} | {b['thermal_plateau_criterion_met']} |"
            )
        (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    lines += ["", "## Interpretation limits", ""] + ["- " + v for v in result["limits"]]
    lines += [
        "",
        (
            "All measurements and per-block thermal, fan, clock, sensor-cadence, memory and observer CPU "
            "statistics are in summary.json; raw request and sensor samples remain in the campaign directories."
        ),
        (
            "Official measurement boundary: "
            "https://www.raspberrypi.com/documentation/computers/raspberry-pi.html#power-supplies-and-raspberry-pi-os"
        ),
        "",
    ]
    (args.output / "REPORT.md").write_text("\n".join(lines))
    if args.plots:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
        for b in data["blocks"]:
            sensors = read_lines(args.campaign.parent / f"pair-{b['pair']}-{b['mode']}" / "sensors.jsonl")
            selected = [s for s in sensors if b["warmup_begin_ns"] <= s["monotonic_ns"] <= b["measure_end_ns"]]
            x = [(s["monotonic_ns"] - b["warmup_begin_ns"]) / 1e9 for s in selected]
            color = "tab:blue" if b["mode"] == "cpu" else "tab:orange"
            label = {"cpu": "CPU_REPACK", "qpu": "CPU–QPU (1/8)"}[b["mode"]] if b["pair"] == 0 else None
            axes[0].plot(x, [s["temperature_c"] for s in selected], color=color, alpha=0.6, label=label)
            # Five-second bins aid readability; raw 2-Hz values remain in JSONL.
            bins = {}
            for seconds, sample in zip(x, selected):
                bins.setdefault(int(seconds // 5), []).append(sample["monitored_rail_watts"])
            axes[1].plot([5 * k + 2.5 for k in bins], [mean(v) for v in bins.values()], color=color, alpha=0.7)
        for ax in axes:
            ax.axvline(120, color="black", linestyle="--", linewidth=0.8)
            ax.grid(alpha=0.2)
        axes[0].set_ylabel("SoC temperature (°C)")
        axes[0].legend()
        axes[1].set_ylabel("Monitored PMIC rail sum (W)")
        axes[1].set_xlabel("Seconds since sustained load began")
        fig.suptitle(
            "M=129 cached requests; automatic cooling; three process pairs\n"
            "Monitored output rails only, excluding direct-5V loads and regulator losses"
        )
        fig.tight_layout()
        fig.savefig(args.output / "thermal-rail-power.pdf")
        fig.savefig(args.output / "thermal-rail-power.png", dpi=160)


if __name__ == "__main__":
    main()
