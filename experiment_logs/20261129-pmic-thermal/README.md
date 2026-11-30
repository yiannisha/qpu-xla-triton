# Retained author-run power/thermal evidence, 29 November 2026

- [Results and interpretation](REPORT.md)
- [Protocol and fresh-run commands](METHOD.md)
- [Machine-readable summary](summary.json) and [primary per-block CSV](blocks.csv)
- [Standalone PDF](thermal-rail-power.pdf) and [PNG](thermal-rail-power.png)
- [Binary/model identities, exact commands and control records](provenance.json)
- [Raw evidence and exact measured-source snapshots](raw.tar.gz)
- [SHA-256 file manifest](SHA256SUMS)

The raw archive contains all pilot, six primary and two supplemental block
records, sensor/request JSONL, server logs, verified kernel/control records,
source snapshots and original commands. No model weights are included. Original
filesystem paths remain in the records; this is an internal author-run evidence
bundle, not an anonymized submission or independent artifact evaluation.

The PDF shows raw temperature traces and five-second means of monitored-rail
power; the dashed line is the nominal 120-second warmup threshold. Actual
measurement boundaries finish the last request and are retained in JSON.
The eight blocks complete 620 post-warmup measured requests, including 43,820
QPU dispatches. All model/server/plugin hashes still matched after execution.

To regenerate the numerical/plot report without inference:

```bash
mkdir -p build/retained-pmic-thermal
tar -xzf experiment_logs/20261129-pmic-thermal/raw.tar.gz \
  -C build/retained-pmic-thermal
RAW=build/retained-pmic-thermal/20261129-pmic-thermal
uv run --locked python scripts/summarize_pmic_thermal.py \
  --campaign "$RAW/sustained/campaign.json" \
  --control "$RAW/sustained-control/process.json" \
  --pilot "$RAW/pilot/campaign.json" \
  --pilot-control "$RAW/pilot-control/process.json" \
  --supplemental-campaign "$RAW/sustained-m257/campaign.json" \
  --supplemental-control "$RAW/m257-control/process.json" \
  --output build/retained-pmic-thermal-analysis --plots
```

The summary's primary comparisons bootstrap three process pairs, not hundreds
of correlated requests. The one supplemental pair has no confidence interval.
These uncalibrated rail estimates do not establish whole-board/input energy
or demonstrate an energy saving. Temperatures characterize only the observed
sustained workload, existing automatic fan control and unmeasured ambient.
