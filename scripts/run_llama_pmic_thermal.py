"""Sustained matched FFN requests with monitored-PMIC-rail energy and thermal logging.

Run inside run_rebuttal_diagnostics.py for governor, swap and verified MMU controls.
Rail sums exclude direct-5V loads and conversion losses; there is no external meter.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.llama_cpp_common import collect_environment, sha256_file, utc_now, write_json_atomic  # noqa: E402
from scripts.pmic_thermal import Sampler, integrate  # noqa: E402
from scripts.run_llama_cpp_qpu_evaluation import (  # noqa: E402
    _available_loopback_port,
    _build_server_request,
    _context_prompt,
    _post_json,
    _process_memory,
    _response_semantics,
    _wait_for_health,
    build_server_command,
)
from scripts.run_llama_cpp_qpu_ffn_island_agentic_eval import base_case  # noqa: E402
from scripts.run_llama_cpp_qpu_ffn_island_eval import (  # noqa: E402
    ISLAND_PREFIX,
    WEIGHT_PREFIX,
    manifest_programs,
    parse_prefixed_json,
    require_no_competing_workloads,
    run_correctness_preflight,
    validate_candidate,
    wait_until_cool,
)


def now():
    """Use the same monotonic clock for workload windows and sensor timestamps."""
    return time.monotonic_ns()


class Server:
    """Keep one pinned model resident while restoring the same prefix between requests."""

    def __init__(self, args, mode, directory, programs):
        """Preserve stdout/stderr and validate each measured QPU request."""
        self.args, self.mode, self.directory, self.programs = args, mode, directory, programs
        self.case = base_case(args.model, 512, args.suffix_tokens, 4)
        self.port = _available_loopback_port()
        self.command = build_server_command(args.server, self.case, self.port)
        self.weights = []
        self.canonical = None
        self.process = None

    def __enter__(self):
        """Exclude model loading and initial prefix population from measured windows."""
        self.directory.mkdir(parents=True)
        self.writer = (self.directory / "server.log").open("wb", buffering=0)
        self.reader = (self.directory / "server.log").open()
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("GGML_QPU_") and k not in {"LD_PRELOAD", "LD_LIBRARY_PATH"}
        }
        env.update({"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"})
        if self.mode == "qpu":
            env.update(
                {
                    "LD_PRELOAD": str(self.args.plugin),
                    "GGML_QPU_FFN_ISLAND": "1",
                    "GGML_QPU_FFN_ISLAND_FRACTION": "0.125",
                    "GGML_QPU_FFN_ISLAND_WGS": "24",
                    "GGML_QPU_FFN_ISLAND_MIN_ROWS": "64",
                    "GGML_QPU_FFN_ISLAND_MAX_ROWS": "528",
                    "GGML_QPU_TELEMETRY": "1",
                }
            )
        self.process = subprocess.Popen(self.command, env=env, stdout=self.writer, stderr=subprocess.STDOUT)
        try:
            _wait_for_health(self.port, self.process, 180)
            self.prompt, self.prefix, self.suffix = _context_prompt(self.port, self.case, 60)
            self.endpoint, self.payload = _build_server_request(self.case)
            self.payload.update(prompt=self.prompt, cache_prompt=True)
            self.request_file = (self.directory / "requests.jsonl").open("w")
            self.prepare()
            return self
        except BaseException:
            self.close()
            raise

    def logs(self):
        """Consume telemetry incrementally, preserving weight registration once."""
        text = self.reader.read()
        self.weights.extend(parse_prefixed_json(text, WEIGHT_PREFIX))
        return parse_prefixed_json(text, ISLAND_PREFIX)

    def prepare(self):
        """Trim back to the identical 512-token prefix to prevent suffix cache reuse."""
        _, response = _post_json(
            self.port,
            "/completion",
            {"prompt": self.prefix, "n_predict": 0, "cache_prompt": True, "temperature": 0.0, "seed": 1234},
            180,
        )
        if response.get("tokens_cached") != 512:
            raise RuntimeError("prefix restoration did not leave exactly 512 cached tokens")
        self.logs()

    def request(self, phase, index):
        """Bracket only the post-prefix HTTP request; preparation is separately excluded."""
        self.prepare()
        begin = now()
        _, response = _post_json(self.port, self.endpoint, self.payload, 180)
        end = now()
        events = self.logs()
        timings = response["timings"]
        cache_n, prompt_n = int(timings["cache_n"]), int(timings["prompt_n"])
        if not (0 < cache_n <= 512 and prompt_n == len(self.prompt) - cache_n):
            raise RuntimeError(f"unexpected cached-request context: {timings}")
        semantics = _response_semantics(response, "completion")
        if not semantics["token_ids"] or semantics["token_count"] != 1:
            raise RuntimeError("request did not return one retained greedy token")
        identity = {k: semantics[k] for k in ("token_ids", "content", "stop_reason", "tool_calls")}
        if self.canonical is None:
            self.canonical = identity
        if self.canonical != identity:
            raise RuntimeError("identical requests returned different greedy outputs")
        validation = {"valid": not events, "dispatch_count": 0}
        if self.mode == "qpu":
            validation = validate_candidate(
                events,
                self.weights,
                rows=self.args.suffix_tokens + 1,
                minimum_rows=64,
                maximum_rows=528,
                programs=self.programs,
            )
            if validation["event_count"] != 35:
                raise RuntimeError(f"request island count changed: {validation}")
        if not validation["valid"]:
            raise RuntimeError(f"request execution contract failed: {validation}")
        record = {
            "phase": phase,
            "index": index,
            "begin_ns": begin,
            "end_ns": end,
            "wall_ns": end - begin,
            "timings": timings,
            "semantics": identity,
            "dispatch_count": validation["dispatch_count"],
            "physical_m": validation.get("observed_physical_rows", []),
        }
        self.request_file.write(json.dumps(record) + "\n")
        self.request_file.flush()
        return record

    def close(self):
        """Terminate only this server, retaining final memory and logs."""
        if self.process is not None:
            self.memory = _process_memory(self.process.pid)
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=15)
        for name in ("request_file", "reader", "writer"):
            value = getattr(self, name, None)
            if value is not None:
                value.close()

    def __exit__(self, *exc):
        """Preserve logs after any numerical, driver or HTTP failure."""
        self.close()


@contextmanager
def logger(path, enabled, interval):
    """Use identical request execution with optional PMIC sampling for overhead pilots."""
    if enabled:
        with Sampler(path, interval) as sampler:
            yield sampler
            time.sleep(interval * 1.5)
    else:
        yield None


def pilot(args, mode, programs):
    """Alternate logger-on/off mini-blocks within one process; diagnostic overhead only."""
    wait_until_cool(55, 600)
    result = {"mode": mode, "groups": []}
    rng = random.Random(20261129)
    with Server(args, mode, args.output / f"pilot-{mode}", programs) as server:
        for i in range(4):
            server.request("pilot-warmup", i)
        for pair in range(3):
            order = [False, True]
            rng.shuffle(order)
            for enabled in order:
                with logger(
                    server.directory / f"sensors-{pair}-{int(enabled)}.jsonl", enabled, args.interval
                ) as sampler:
                    requests = [server.request(f"pilot-{pair}-{int(enabled)}", i) for i in range(2)]
                result["groups"].append(
                    {
                        "pair": pair,
                        "logger": enabled,
                        "requests": requests,
                        "overhead": sampler.overhead if sampler else None,
                    }
                )
        result["semantics"] = server.canonical
    return result


def block(args, mode, pair, programs):
    """Collect resident idle, sustained warmup, and steady service/request windows."""
    require_no_competing_workloads("before thermal block")
    wait_until_cool(55, 600)
    result = {"mode": mode, "pair": pair, "requests": []}
    directory = args.output / f"pair-{pair}-{mode}"
    with Server(args, mode, directory, programs) as server:
        with Sampler(directory / "sensors.jsonl", args.interval) as sampler:
            result["idle_begin_ns"] = now()
            time.sleep(args.idle_seconds)
            result["idle_end_ns"] = now()
            result["warmup_begin_ns"] = now()
            index = 0
            while (now() - result["warmup_begin_ns"]) / 1e9 < args.warmup_seconds:
                server.request("warmup", index)
                index += 1
                sampler.check()
            result["measure_begin_ns"] = now()
            last_progress = time.monotonic()
            while (now() - result["measure_begin_ns"]) / 1e9 < args.measure_seconds:
                result["requests"].append(server.request("measurement", len(result["requests"])))
                sampler.check()
                if time.monotonic() - last_progress >= 30:
                    print(
                        f"{utc_now()} pair={pair} mode={mode} measured_requests={len(result['requests'])} "
                        f"temperature={sampler.samples[-1]['temperature_c']}",
                        flush=True,
                    )
                    last_progress = time.monotonic()
            result["measure_end_ns"] = now()
            time.sleep(args.interval * 2)
        result["sampler_overhead"] = sampler.overhead
        result["service_rail_joules"] = integrate(
            sampler.samples, result["measure_begin_ns"], result["measure_end_ns"]
        )
        idle_s = (result["idle_end_ns"] - result["idle_begin_ns"]) / 1e9
        result["resident_idle_monitored_rail_watts"] = (
            integrate(sampler.samples, result["idle_begin_ns"], result["idle_end_ns"]) / idle_s
        )
        for request in result["requests"]:
            request["monitored_rail_joules"] = integrate(sampler.samples, request["begin_ns"], request["end_ns"])
        result["semantics"] = server.canonical
    result["process_memory"] = server.memory
    write_json_atomic(directory / "block.json", result)
    return result


def main():
    """Run a bounded campaign, preserving failures and every raw sample."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--plugin", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--integration", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=3)
    p.add_argument("--suffix-tokens", type=int, choices=(128, 256), default=128)
    p.add_argument("--warmup-seconds", type=float, default=120)
    p.add_argument("--measure-seconds", type=float, default=300)
    p.add_argument("--idle-seconds", type=float, default=30)
    p.add_argument("--interval", type=float, default=0.5)
    p.add_argument("--pilot-only", action="store_true")
    p.add_argument("--skip-pilot", action="store_true")
    p.add_argument(
        "--pilot-record",
        type=Path,
        help="completed matching pilot campaign when continuing without new preflights/pilots",
    )
    p.add_argument(
        "--skip-preflight",
        action="store_true",
        help="only for a continuation with separately retained successful preflights",
    )
    args = p.parse_args()
    for name in ("server", "plugin", "model", "integration", "output"):
        setattr(args, name, getattr(args, name).resolve())
    if args.output.exists() and any(args.output.iterdir()):
        p.error("output must be empty")
    if args.pairs < 1 or min(args.warmup_seconds, args.measure_seconds, args.idle_seconds, args.interval) <= 0:
        p.error("all counts and durations must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    record = {
        "kind": "pmic-rail-thermal-diagnostic-v1",
        "started_utc": utc_now(),
        "scope": (
            "monitored PMIC output rails only; excludes direct-5V loads/conversion losses; "
            "uncalibrated on-board estimates, not board/input power"
        ),
        "ambient_temperature": "not externally measured",
        "fan_policy": "existing automatic policy, unchanged",
        "configuration": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "identity": {name: sha256_file(getattr(args, name)) for name in ("server", "plugin", "model")},
        "source_identity": {
            str(path.relative_to(ROOT)): sha256_file(path)
            for path in (ROOT / "scripts/pmic_thermal.py", ROOT / "scripts/run_llama_pmic_thermal.py")
        },
        "environment_before": collect_environment(),
        "pilots": [],
        "blocks": [],
    }

    def save():
        write_json_atomic(args.output / "campaign.json", record)

    programs = manifest_programs(ROOT / "integrations/llama_cpp/generated/manifest.json")
    prior = None
    if args.skip_pilot or args.skip_preflight:
        if args.pilot_record is None:
            p.error("continuation requires --pilot-record from the successful matching pilot")
        prior = json.loads(args.pilot_record.read_text())
        if not prior.get("completed") or prior.get("identity") != record["identity"]:
            p.error("pilot did not complete or model/server/plugin identities differ")
        if len(prior.get("preflights", [])) != 3 or any(x["returncode"] for x in prior["preflights"]):
            p.error("matching pilot has no complete mandatory preflights")
        record["prior_pilot"] = {"path": str(args.pilot_record.resolve()), "sha256": sha256_file(args.pilot_record)}
    save()
    try:
        if not args.skip_preflight:
            print(f"{utc_now()} mandatory numerical preflights", flush=True)
            record["preflights"] = run_correctness_preflight(
                (
                    (args.integration / "qpu_repack_stride_smoke",),
                    (args.integration / "qpu_ffn_island_graph_smoke",),
                    (args.integration / "qpu_ffn_island_model_smoke", args.model),
                )
            )
            save()
        if not args.skip_pilot:
            for mode in ("cpu", "qpu"):
                print(f"{utc_now()} logger overhead pilot mode={mode}", flush=True)
                record["pilots"].append(pilot(args, mode, programs))
                save()
        if not args.pilot_only:
            rng = random.Random(20261129)
            for pair in range(args.pairs):
                order = ["cpu", "qpu"]
                rng.shuffle(order)
                for mode in order:
                    print(f"{utc_now()} starting sustained pair={pair} mode={mode}", flush=True)
                    record["active"] = {"pair": pair, "mode": mode}
                    save()
                    record["blocks"].append(block(args, mode, pair, programs))
                    save()
        outputs = [x["semantics"] for x in record["pilots"] + record["blocks"]]
        if prior is not None and prior["configuration"].get("suffix_tokens", 128) == args.suffix_tokens:
            outputs.extend(x["semantics"] for x in prior["pilots"])
        if outputs and any(x != outputs[0] for x in outputs):
            raise RuntimeError("CPU/QPU greedy outputs differ")
        record["completed"] = True
    except BaseException as error:
        record["completed"] = False
        record["error"] = repr(error)
        raise
    finally:
        record["finished_utc"] = utc_now()
        record["environment_after"] = collect_environment()
        save()


if __name__ == "__main__":
    main()
