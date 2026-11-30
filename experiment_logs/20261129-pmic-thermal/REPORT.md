# Sustained thermal and monitored-PMIC-rail measurements

monitored PMIC output rails only; excludes direct-5V loads/conversion losses; uncalibrated on-board estimates, not board/input power

M=129 latency decreased 2.90% in these instrumented sustained blocks. The monitored-rail energy comparison does not demonstrate a saving: its paired process-block interval spans parity. Median process means were 24.899 J/request on CPU and 25.085 J/request with CPU–QPU.
All 521 measured requests completed. The warmup-inclusive peak was 77.10 C. Active undervoltage/throttling sample counts: 0/0. The predefined late-plateau criterion was met in 4/6 blocks; unmet cases were retained rather than extended or rerun.

Three randomized CPU_REPACK/CPU–QPU process pairs; 512-token resident prefix, repeated identical 128-token suffix requests and one greedy output token.
Each block restores its prefix before every request, logs at nominal 2 Hz, idles 30 s, warms for 120 s and measures for at least 300 s.
Governors, swap and verified repeated-MMU logging are controlled/restored by the outer wrapper. Model loading and prefix preparation are outside request-energy windows.

| Pair | Mode | Requests | Mean request ms | Monitored rail W during requests | Monitored rail J/request | Mean / peak C | Last-minute mean C | Late slope C/min | Plateau criterion |
|---:|---|---:|---:|---:|---:|---|---:|---:|---|
| 0 | qpu | 88 | 3080.388 | 8.1774 | 25.1897 | 72.73 / 77.10 | 72.52 | -0.021 | True |
| 0 | cpu | 86 | 3176.722 | 7.8899 | 25.0639 | 72.70 / 76.00 | 72.58 | -0.041 | True |
| 1 | cpu | 86 | 3166.213 | 7.8641 | 24.8994 | 72.39 / 76.00 | 72.14 | -0.027 | True |
| 1 | qpu | 88 | 3070.579 | 8.0873 | 24.8328 | 73.08 / 77.10 | 72.64 | -0.177 | True |
| 2 | cpu | 86 | 3172.505 | 7.7735 | 24.6614 | 72.57 / 76.00 | 72.48 | -0.258 | False |
| 2 | qpu | 87 | 3107.168 | 8.0734 | 25.0854 | 73.07 / 76.55 | 72.59 | -0.237 | False |

## Paired process-block comparisons

Ratios are CPU/QPU. Bootstrap intervals preserve the three process pairs (10,000 resamples).

- request_mean_ms: CPU/QPU medians 3172.51/3080.39; ratio 1.02990, 95% interval [1.02103, 1.03127].
- request_monitored_rail_mean_w: CPU/QPU medians 7.86411/8.08733; ratio 0.97240, 95% interval [0.96285, 0.97240].
- request_monitored_rail_j_per_request: CPU/QPU medians 24.8994/25.0854; ratio 0.99259, 95% interval [0.98310, 1.00268].
- service_monitored_rail_j_per_request: CPU/QPU medians 27.3827/27.5774; ratio 0.99294, 95% interval [0.98140, 1.00080].

## Observer pilot

- cpu: unlogged/logged latency ratio 1.01263, mini-block interval [0.99842, 1.01678].
- qpu: unlogged/logged latency ratio 0.97986, mini-block interval [0.97829, 0.99938].

## Supplemental M=257 shape check

One fresh CPU/QPU process pair, 256-token suffix and the same 512-token prefix, 120-second warmup and at least 300-second measurement per process. This is descriptive, with no confidence interval. Numerical preflights already covered M=257; the logger-overhead pilot was at M=129, not this supplemental workload.

| Mode | Requests | Mean request ms | Monitored rail W | Monitored rail J/request | Service rail J/request | Mean / peak C | Late slope C/min | Plateau criterion |
|---|---:|---:|---:|---:|---:|---|---:|---|
| qpu | 50 | 5732.030 | 7.9622 | 45.6398 | 48.0613 | 73.08 / 76.55 | -0.223 | False |
| cpu | 49 | 5806.583 | 7.8036 | 45.3123 | 47.7246 | 72.70 / 77.10 | 0.377 | False |

## Interpretation limits

- Not whole-board/input/wall power; direct-5V loads and conversion losses are excluded.
- On-board sensor calibration/accuracy and common systematic error were not independently established.
- Three process pairs are exploratory; individual requests are not independent confidence-interval units.
- Ambient temperature was not measured; stock automatic fan control was retained and logged.
- Observer CPU and logger-on/off pilot are reported; a nondetectable offset does not prove zero bias.
- Prefix trimming is outside request energy; service-block energy includes between-request work.

All measurements and per-block thermal, fan, clock, sensor-cadence, memory and observer CPU statistics are in summary.json; raw request and sensor samples remain in the campaign directories.
Official measurement boundary: https://www.raspberrypi.com/documentation/computers/raspberry-pi.html#power-supplies-and-raspberry-pi-os
