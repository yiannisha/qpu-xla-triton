# Protocol: monitored PMIC rails and sustained thermals

Declared 2026-11-29. This is a bounded on-board-sensor diagnostic, without an external power meter or ambient thermometer.

- Use the corrected Release November server/plugin and the pinned Gemma model. Preserve all binary/model/source identities in the campaign record.
- Run the mandatory stride, joined FFN and six full-vocabulary preflights. Preserve kernel logs with repeated MMU logging enabled and verified; abort on voltage/GPU faults. Controls restore performance governors, swap and driver logging afterward.
- Run a logger overhead pilot independently for CPU and QPU: four warmup requests, then three randomized on/off mini-block pairs with two requests per mini-block. This quantifies observer perturbation, not independent-process performance.
- Main study: three randomized CPU/QPU process pairs, each with a fresh resident server. Gate initial SoC temperature at 55 C before server launch. Keep the existing fan control policy unchanged.
- Each server prepares a deterministic 512-token prefix. Before every request restore that prefix, then evaluate the identical 128-token suffix and return one greedy token. This prevents later requests from silently reusing the suffix. Validate cache counts and every QPU request's 35 FFN islands, M=129, four dispatches/island, program identities and zero fallback. Compare complete retained output identities across placements.
- After setup, collect 30 seconds of loaded idle, at least 120 seconds of repeated-request warmup, then at least 300 seconds of measurement. Finish the last request instead of truncating it.
- Sample all PMIC ADC rails and SoC temperature/fan state at nominal 2 Hz; query clocks at nominal 1 Hz. Use monotonic ADC-read midpoint timestamps and retain read begin/end times. Store per-rail voltage/current/power, input voltage, temperature, clocks, fan RPM/PWM and throttling bits.
- Monitored rail power is the sum of V*I for channels that supply both readings. EXT5V_V has no matching input-current channel and is never used to invent total input power. Regulator losses and unmonitored direct-5V/USB/fan loads are not included. Sensor accuracy/calibration and low-current resolution are not independently established.
- Integrate with trapezoids and interpolated boundaries. Reject unbracketed windows or sensor gaps over two seconds. Request windows include the complete HTTP request but exclude prefix restoration; sustained service windows also include restoration and between-request bookkeeping. Report both boundaries rather than conflating them.
- Report gross monitored-rail energy first. Loaded-idle-adjusted energy is an additional estimate, not a replacement for gross energy.
- Aggregate requests inside each process before statistical comparison. Bootstrap the three process pairs (10,000 resamples), not individual correlated requests. Intervals do not account for common sensor bias, absent ambient measurement or observer bias.
- Thermal summaries include load peak, measurement mean, last-minute mean, fan/clock ranges and throttling. The descriptive late-plateau criterion is |slope| <=0.2 C/min over the last 180 seconds plus three last-minute means within 1 C. If a block misses it, report the miss; do not extend/rerun merely until it passes.
- Raw logs and every failed/incomplete attempt remain retained. These measurements do not retrospectively prove paper energy savings or sustained reliability outside the observed duration/configuration.

Sensor scope: https://www.raspberrypi.com/documentation/computers/raspberry-pi.html#power-supplies-and-raspberry-pi-os
PMIC rail-method example: https://learn.arm.com/learning-paths/cross-platform/rpi5-energy-per-token/read-the-pmic/

## Supplemental shape check

After completing the predeclared three M=129 process pairs, run one additional M=257 CPU/QPU pair with a 256-token suffix. Keep the same binaries, model, split, clocks/control policy, idle, warmup, measurement duration and sensor cadence. The earlier six-case numerical preflight covers M=257; the logger-on/off pilot remains M=129-specific. Compare CPU/QPU output identities within the supplemental pair, not against the different M=129 input. This single pair is descriptive and gets no confidence interval. It cannot establish general size sensitivity.

## Reproduce

Use new empty output directories. Supply the pinned assets/builds from artifact/ASSETS.md and artifact/VALIDATION.md; do not substitute an unfixed native library. Normal Linux sudo access to governors, swap and the V3D debug_mmu flag is required by the wrapper. The existing automatic fan policy is logged and left unchanged. Keep unrelated CPU/QPU workloads stopped.

```bash
# Explicit external asset paths; use absolute paths here.
SERVER=/path/to/corrected/llama-server
PLUGIN=/path/to/corrected/libggml-qpu-inline.so
INTEGRATION=/path/to/native/build
MODEL=/path/to/gemma-model.gguf
OUT=benchmark_runs/new-pmic-thermal

# Preflights and logger perturbation pilot; no sustained blocks yet.
uv run --locked python scripts/run_rebuttal_diagnostics.py \
  --output "$OUT/pilot-control" --timeout 1800 -- \
  uv run --locked python scripts/run_llama_pmic_thermal.py \
  --server "$SERVER" --plugin "$PLUGIN" --integration "$INTEGRATION" \
  --model "$MODEL" --output "$OUT/pilot" --pilot-only

# Main three process pairs. Binary/model hashes must match the pilot.
uv run --locked python scripts/run_rebuttal_diagnostics.py \
  --output "$OUT/sustained-control" --timeout 5400 -- \
  uv run --locked python scripts/run_llama_pmic_thermal.py \
  --server "$SERVER" --plugin "$PLUGIN" --integration "$INTEGRATION" \
  --model "$MODEL" --output "$OUT/sustained" \
  --pairs 3 --suffix-tokens 128 --idle-seconds 30 --warmup-seconds 120 \
  --measure-seconds 300 --interval 0.5 \
  --skip-preflight --skip-pilot --pilot-record "$OUT/pilot/campaign.json"

# Optional, descriptive M=257 pair; not independent confirmation.
uv run --locked python scripts/run_rebuttal_diagnostics.py \
  --output "$OUT/m257-control" --timeout 2400 -- \
  uv run --locked python scripts/run_llama_pmic_thermal.py \
  --server "$SERVER" --plugin "$PLUGIN" --integration "$INTEGRATION" \
  --model "$MODEL" --output "$OUT/sustained-m257" \
  --pairs 1 --suffix-tokens 256 --idle-seconds 30 --warmup-seconds 120 \
  --measure-seconds 300 --interval 0.5 \
  --skip-preflight --skip-pilot --pilot-record "$OUT/pilot/campaign.json"

# Analyze only after hardware timing has finished.
uv run --locked python scripts/summarize_pmic_thermal.py \
  --campaign "$OUT/sustained/campaign.json" \
  --control "$OUT/sustained-control/process.json" \
  --pilot "$OUT/pilot/campaign.json" --pilot-control "$OUT/pilot-control/process.json" \
  --supplemental-campaign "$OUT/sustained-m257/campaign.json" \
  --supplemental-control "$OUT/m257-control/process.json" \
  --output experiment_logs/new-pmic-thermal --plots
```

Omit the two supplemental analysis arguments when only the main study ran. Analysis requires all six primary blocks; never summarize an incomplete main study as completed. Primary output is summary.json, blocks.csv, REPORT.md and PDF/PNG traces. Original campaign paths are preserved in raw records, including local asset paths; sanitize copies before anonymous publication.
