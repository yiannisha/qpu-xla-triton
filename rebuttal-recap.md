# Rebuttal recap

Prepared 26 November 2026 from the latest verified `main`,
`4cefb8689a4792fef76ddea29909b9291bebb753`. This is the complete working
recap, not the response to paste into HotCRP. It consolidates the October
rebuttal experiments and the subsequent November artifact, manuscript and
hardware-correction work. Its original preparation ran no additional hardware.
Updated 29 November with the new monitored-PMIC-rail/thermal campaign below;
historical measurements remain unchanged.

## Current conclusions

- The native CPU–QPU FFN integration produces a modest complete cached-request
  benefit on the evaluated Gemma configuration. The corrected November author
  run measures 1.0431x, with 95% interval [1.0231, 1.0504].
- Prompt behavior depends on shape and campaign. The latest M=129 prompt
  median is positive, but its interval spans parity. The latest M=257 prompt
  interval is above parity; the original paper's M=257 interval was not.
- Instrumented October FFNs finish predominantly on the CPU branch. The
  projection-only tail in Figure 5 cannot explain the integrated FFN by
  substitution. Component evidence identifies observed costs, without proving
  memory contention or the cause of each historical percentage.
- The corrected six-cell split screen yields no promoted policy. One eighth
  was fixed before corrected confirmation; it is not established as optimal.
- Matched ablations establish a serialization penalty. They do not establish
  separate positive gains from avoiding compaction or intermediate materialization.
- Native MTP, convolution, fused bias-plus-ReLU and whole-ResNet controls retain
  CPU-favorable outcomes. Depthwise attempts failed and remain excluded.
- Two native Q4 GEMM read-boundary bugs were subsequently isolated and fixed.
  The corrected six-case model diagnostic and full protocol show zero observed
  MMU faults with repeated fault logging verified. This does not resolve every
  historical SmolVLA/depthwise hang or establish sustained reliability.
- SmolVLA misses its predefined FP32 output gates; W8A8 ResNet loses accuracy.
  Whole-board/input energy, robot success and complete production VLA latency
  remain unmeasured. The 29 November addendum below records new monitored-PMIC-rail
  estimates and bounded thermal observations.
- Source, bibliography, artifact appendix and a local manuscript review draft
  are now integrated. A public archival deposit, anonymous-package upload,
  manuscript submission and independent artifact/badge evaluation are not
  established by the repository work.

## Evidence and revision map

| Evidence | Purpose |
|---|---|
| [29 November power/thermal report](experiment_logs/20261129-pmic-thermal/REPORT.md) | New bounded sustained-load temperatures and monitored-rail power/energy estimates; not whole-board energy |
| [BUG_FIX_RESULTS.md](BUG_FIX_RESULTS.md) | Corrected September FFN baseline, stride repair, headline timings and exclusions |
| [October TODO 1/2 report](experiment_logs/20261028-rebuttal/TODO1-2-REPORT.md) | FFN shares, timestamps, full split grid, numerical outcomes and MMU qualifications |
| [October TODO 3–9 report](experiment_logs/20261028-rebuttal/REPORT.md) | Mechanism ablations, MTP, convolution, fused CPU control, whole ResNet and audits |
| [October summary](experiment_logs/20261028-rebuttal/summary.json) | Machine-readable comparisons and intervals |
| [October provenance](experiment_logs/20261028-rebuttal/provenance.json) and [raw records](experiment_logs/20261028-rebuttal/raw/) | Commands, identities, process samples, failed attempts and compressed logs |
| [Clean-build evidence](artifact/evidence/clean-build/summary.json) | Initial installation/build and bounded exercisability, including a rejected prompt campaign |
| [Initial full-run evidence](artifact/evidence/manuscript-validation/summary.json) | Preserved unoptimized integration run; qualified by build mismatch and logging limitations |
| [Build mismatch](artifact/evidence/manuscript-validation/build-mismatch.json) | Why that attempt did not reproduce the historical Release build |
| [MMU investigation](artifact/MMU-INVESTIGATION.md) and [diagnosis](artifact/evidence/kernel-bounds-fix/diagnosis.json) | Fault observability, trace attribution and the two read-boundary fixes |
| [Corrected full-run summary](artifact/evidence/kernel-bounds-fix/summary.json) | Current authoritative fresh prompt/cached-request and producer outcomes |
| [Validation record](artifact/VALIDATION.md) | Tests, installation, full protocol, packaging and manuscript checks |
| [Official paper map](artifact/PAPER.md) | Exact supplied PDF identity and all 39 tables/five figures |
| [Applied manuscript edits](artifact/MANUSCRIPT-EDITS.md), [patch](artifact/manuscript-ae.patch), [revision identity](artifact/manuscript-revision.json) | Qualifications, attribution and local draft provenance |
| [Clarification log](artifact/CLARIFICATIONS.md) and [limitations](artifact/LIMITATIONS.md) | Status changes, preserved failures and outstanding scope |
| [coa.md](coa.md), [HOWTO.md](HOWTO.md), [artifact README](artifact/README.md) | Experiment handoff and current reproduction workflows |

Implementation milestones: `f2cf2be` added the TODO 1/2 handoff; `9595620`
added October controls/results; `e190202` prepared the artifact; `434177d`
aligned it with the supplied manuscript; `0c1b5f4` fixed bounds and completed
the corrected reproduction; `4cefb86` recorded GPL-2.0-only for newer
author-owned software/documentation while preserving existing notices.

## Measurement rules retained throughout

The principal model is Gemma 4 E2B Q4_K_XL with evaluated Q4_0 FFN tensors:
SHA-256 `e531007218dfab990486a5de7676a6932d6ea8dea233d1f698d7c21cf8a16889`.
The upstream llama.cpp base is `91d2fc387529940230555abd297a8b5e99737d3f`,
with the five ordered integration patches, including stride-aware repacking.
There are 35 FFNs: 15 of width 6144 and 20 of width 12288. The retained FFN
configuration uses four CPU threads, a one-eighth QPU channel share and WGS=24.
Model/build/program identities remain specific to each campaign.

Speedup means reference latency divided by candidate latency. Complete request,
complete operator, prepared region, instrumented diagnostic and device event
are different boundaries. CPU and QPU durations overlap; they must not be
added to reconstruct latency. Submit-to-observed-completion includes queueing,
device work and observation, and is not pure arithmetic or pure launch cost.

Controlled runs use performance governors, disabled swap, randomized order,
a 65 C start gate, numerical and execution checks, and recorded host state.
Runners restore governors/swap. Latest runners additionally enable and verify
repeated MMU logging, abort on GPU errors and restore that parameter. A process
exit of zero or an identical greedy token does not override a kernel failure.

Full-prompt confirmation uses five independent processes per placement at each
M and 10,000 independent two-sample bootstrap resamples. Cached confirmation
uses 15 process pairs and paired bootstrapping. Within-process operator
intervals characterize sample variation only. No acceptance gate was relaxed.

## Run ledger and outcomes

### Baseline correctness and original paper measurements

The historical CPU prefix incorrectly used width 5376 as its source-row stride
although rows remained 6144 floats apart. Patch 0005 separates width from
physical stride. All timings of the shortened-stride implementation are invalid.
The matching Q8 interleavings pass byte-for-byte comparisons against compact
quantization, including guarded small and production cases.

| Original corrected boundary | CPU ms | CPU–QPU ms | Speedup [95% interval] |
|---|---:|---:|---|
| Full prompt M=129 | 2116.016 | 2045.965 | 1.0342 [1.0090, 1.1104] |
| Full prompt M=257 | 4451.305 | 4420.986 | 1.0069 [0.9651, 1.0168] |
| Cached-request wall, physical M=129 | 3195.809 | 3079.077 | 1.0379 [1.0241, 1.0520] |

These are the paper's existing results, not new October/November measurements.
They yield 3.31%, 0.68% and 3.65% latency reductions. The cached request
prepopulates 512 tokens outside timing, adds a 128-token suffix and returns
one greedy token; five replayed prefix tokens produce physical FFN M=129.
All 15 original cached pairs favored the candidate, with identical greedy
outputs, 525 islands, 2100 dispatches and no fallback. Median peak RSS increased
from 3.905 to 4.102 GiB, approximately 201.5 MiB.

Synthetic joined-FFN maximum errors are 0.0015990 at M=129 and 0.0016147 at
M=257. Injected software failure recovery matches the candidate reference.
Six full-vocabulary checks retain maximum probability error 1.438e-5,
TV 1.805e-5 and KL 7.843e-7, below gates 1e-4, 1e-4 and 1e-5. Raw logits
are not identical: maximum raw/shift-centered differences are 0.6361/0.3495.

### Power-limited attempts and handoff

Early 28 October attempts encountered fresh undervoltage and interruptions,
including reboots. Some stride/synthetic checks completed, but model preflights
and production timing did not. A one-sample CPU-only observation of 2934.522 ms
under ondemand with undervoltage is excluded. It demonstrates that a voltage
event occurred without QPU inference, not the cause of later shutdowns.

The first TODO 1 diagnostic aborted during model loading. A later pair of
attempts aborted at 06:54:21 UTC and 06:55:45 UTC for fresh voltage events,
before complete model/timing verdicts. Those local attempt directories remain
under `benchmark_runs/`; they are not distributed release evidence or additional
performance samples. No intervals are inferred from them.

We created `coa.md`, isolated profiling builds, live kernel monitoring, durable
logs, bounded cleanup and nonzero incomplete-run exits so colleagues could run
the work on a reliably powered board. Once power was repaired, the campaigns
below completed. An evaluator self-match was also fixed: workload detection
excludes the evaluator and its ancestors, preserves unrelated competitors and
retains unfiltered process observations. The original failed launch and resumed
screen are archived. This changed guard behavior, not arithmetic or thresholds.

### TODO 1 — integrated FFN breakdown

Twenty instrumented processes: five CPU/candidate pairs at each M. The table
gives medians of within-process sums for each width class, in milliseconds;
warmup layers are excluded. It is not a sum of independently selected layer
medians or a replacement uninstrumented prompt campaign.

| M | Width | CPU-only FFN | Prep | CPU branch | QPU path | Merge | Candidate FFN wall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 129 | 6144 | 389.708 | 50.187 | 332.545 | 256.629 | 3.887 | 392.172 |
| 129 | 12288 | 1030.373 | 67.158 | 920.085 | 697.484 | 6.623 | 995.394 |
| 257 | 6144 | 758.521 | 100.953 | 682.601 | 503.067 | 9.974 | 807.040 |
| 257 | 12288 | 2019.602 | 134.358 | 1876.300 | 1268.847 | 13.774 | 2037.470 |

CPU-only FFNs occupy median process shares **67.69% at M=129** and **66.51% at
M=257**. Shares are calculated within each process before taking the median.
The CPU finishes last in 172/175 measured FFNs at M=129 and all 175 at M=257.
Median exposed QPU tail is zero in every width class.

Across all 35 layers, preparation rises from 116.707 to 236.591 ms, merge from
10.510 to 25.659 ms, CPU branch from 1254.348 to 2555.561 ms and QPU path from
960.492 to 1760.914 ms. The observed path is CPU-dominated. This does not
separate contention from CPU-kernel behavior or prove the precise cause of the
historical 3.31% versus 0.68% difference.

Instrumented prompt ratios are 1.01214 [0.98603, 1.06628] at M=129 and 0.98442
[0.95082, 0.99546] at M=257. All five latter diagnostic pairs favor CPU.
Telemetry records 700 islands/2800 dispatches including warmups, zero fallback.
Two MMU messages occur across the associated TODO 1/2 validation/screen logs;
retain that qualification alongside numerical and dispatch passes.

### TODO 2 — calibration audit and corrected exploratory grid

The recovered 24 historical integrated comparisons predate the stride repair
and have rejected swap conditions. They cannot establish a valid optimum for
the corrected implementation. Corrected historical confirmation fixed one
eighth before evaluation. The prepared eighteen-case table has a different
boundary and excludes input quantization.

The new screen uses M=129/257 and fractions 1/16, 1/8, 3/16, with 24 independent
timing processes, three per baseline/candidate configuration. Every fraction
first passes six full-vocabulary checks; all 18 argmax comparisons match.

| M | QPU fraction | CPU ms | Candidate ms | Speedup [95% interval] | Classification |
|---:|---:|---:|---:|---|---|
| 129 | 1/16 | 2209.615 | 2250.048 | 0.98203 [0.95762, 1.00314] | Inconclusive |
| 129 | 1/8 | 2209.615 | 2193.990 | 1.00712 [0.96892, 1.06911] | Inconclusive |
| 129 | 3/16 | 2209.615 | 2172.981 | 1.01686 [0.97299, 1.02668] | Inconclusive |
| 257 | 1/16 | 4446.638 | 4772.363 | 0.93175 [0.87670, 0.93907] | Loss |
| 257 | 1/8 | 4446.638 | 4455.623 | 0.99798 [0.93828, 1.05388] | Inconclusive |
| 257 | 3/16 | 4446.638 | 4511.789 | 0.98556 [0.92071, 0.99453] | Loss |

All six numerical/execution contracts pass: **0 wins, 4 inconclusive, 2 losses**
by intervals relative to parity. No median reaches 1.05. Three processes per
group give limited uncertainty resolution; shared CPU baseline samples are
not independent across fractions. Actual channel boundaries are 32 aligned.
The screen verifies all 35 layers, four dispatches per island, physical M and
program identities, with 1260 islands/5040 dispatches including warmups and no
fallback. It is exploratory selection evidence, not independent confirmation
of a newly chosen split.

### TODO 3 — matched compaction, residency and concurrency ablations

M=129, fixed 1/8, four CPU threads, WGS=24. Five randomized process blocks each
contain four variants, using the same CPU library and QPU plugin.

| Variant | Prompt median ms | Full / variant [paired 95% interval] |
|---|---:|---|
| Full design | 2255.720 | Reference |
| Compact CPU-owned slice before identical quantizer | 2225.862 | 1.0134 [0.9594, 1.0458] |
| Materialize/restore exact QPU intermediate | 2253.957 | 1.0008 [0.9846, 1.0382] |
| Serialize the same branches | 2974.337 | 0.7584 [0.7338, 0.7690] |

Compaction preserves every CPU-owned channel and uses the matching quantizer
with the compact stride. Materialization copies existing Q8 bytes and scales
out and back, with CPU-access synchronization, without re-quantizing. Its
footprint is 6,842,880 bytes per prompt, copied in each direction; median summed
materialization time is 7.765 ms, potentially overlapping CPU work.

Every variant's six full-vocabulary candidate-logit arrays match the full
variant bit for bit. CPU_REPACK itself is still compared using the fixed
numerical gates, not a bitwise-equivalence claim. Timed telemetry attests 1400
islands and 5600 dispatches, no fallback. Serialization adds 31.86% median
latency. Compaction/materialization intervals span parity, so independent
positive reuse/residency gains are not established. Marginal deltas are not
additive. Existing telemetry is enabled for all variants; these diagnostics
remain separate from original headline measurements.

### TODO 4 — actual production MTP node

Replay the real Q4_0/F32 fixture at M=1, K=256, N=2048 through CPU_REPACK and its
inline hook. Five process pairs, one CPU thread, five warmups and 31 samples per
process; report the median of process medians.

CPU graph **25.037 us**, inline-QPU graph **353.534 us**, ratio **0.07082
[0.07048, 0.07155]**. Maximum output error is 3.5763e-7. All 180 QPU dispatches
including warmups execute without fallback.

| Observable hook component | Median us |
|---|---:|
| Input access / packing / synchronization | 0.481 / 0.093 / 0.649 |
| Submission call | 4.741 |
| Wait until observed completion | 337.387 |
| Output synchronization / copy | 1.926 / 1.056 |
| Complete hook | 346.331 |

These independently aggregated medians need not sum. The enclosing graph also
includes CPU activation preparation, hook lookup and telemetry printing. Wait
dominates the observed hook; it does not isolate device unpacking, memory access
or arithmetic. No empty-dispatch subtraction or hardware-bottleneck ranking
is inferred.

### TODO 5 — convolution breakdown and rejected depthwise

Prepared steady-state W8A8, persistent weights/workspaces, mapped NCHW input
through restored NCHW output; dynamic preparation is included. Each accepted
case uses three warmups and eleven paired samples in its own process. Torch
native FP32 convolution is the CPU control, so representation changes.

| Case | CPU ms | QPU wall ms | Layout/window ms | Prepare total ms | Prepare remainder ms | QPU event ms | Output ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pointwise | 4.482 | 21.209 | 0.007 | 14.757 | 14.750 | 2.535 | 3.283 |
| Dense 3x3 | 7.830 | 48.823 | 16.481 | 38.102 | 20.784 | 6.681 | 4.367 |

Inputs/weights are (1,128,80,80)/(64,128,1,1) and
(1,64,80,80)/(64,64,3,3). Dense padding is one, stride one.
Pointwise avoids window duplication but remains GEMM-backed. Dense 3x3 uses
vectorized im2col. Preparation remainder includes quantization, packing and
bookkeeping; the QPU event includes host submission/wait. Components are
independently aggregated and not additive.

Both preflight errors against the matching W8A8 contract are zero; repeated
invocations pass atol=1e-4, rtol=1e-5. Preflight errors against FP32 are 0.5242
and 1.3214. Ratios are 0.2113 [0.2011, 0.2773] and 0.1604 [0.1250, 0.2240],
with within-process intervals. Host preparation dominates these paths;
dataflow remedies are prospective.

Depthwise uses (1,128,80,80), 128 channelwise 3x3 filters, padding one. The first
all-case attempt has two GPU resets despite completed output checks; the
second has another reset and numerical failure, maximum violating error
19.6850. Both are preserved and rejected. No accepted new depthwise latency
exists. Its current specialized nine-term reduction differs from the historical
lowered path; neither that difference nor the later FFN fix validates these
rejected attempts.

### TODO 6 — matched CPU controls

The fused FP32 bias-plus-ReLU control uses the existing Torch
`aten::_add_relu.out` on shape 16x262128, four threads, persistent inputs and
preallocated outputs. Three warmups and 31 randomized paired samples give
CPU **4.908 ms**, QPU **5.732 ms**, ratio **0.8563 [0.8287, 0.8734]**.
Both preflight outputs are exact. The interval is within one process.
The historical 1.920x result compares against NumPy's two passes; the fused
CPU control is faster than QPU.

A suitable optimized CPU implementation of the exact W8A8 contract was not
available. The lowered INT32 numerical references are not competitive
performance controls. No new CPU quantized runtime was constructed. W8A8
versus FP32 therefore remains a representation-and-placement comparison.

### TODO 7 — complete ResNet-18 FP32 timing

Pinned Torchvision IMAGENET1K_V1 weights and one actual manifest image. The
source dataset is a public 128-pixel ImageNet derivative; V1 preprocessing
produces **1x3x224x224** model input. Do not describe 128x128 as the model's
actual input tensor.

Two warmups and seven paired steady-state samples from preprocessed input to
all 1000 logits give CPU **87.047 ms**, QPU **344.726 ms**, ratio **0.2525
[0.2364, 0.2639]**. Image decode/preprocessing and persistent construction are
excluded for both. Preflight logit maximum error is 1.1921e-5, argmax matches,
and every timed QPU output passes tolerance. All 140 timed convolution calls
dispatch without fallback. This is one-input complete-model timing, not a new
accuracy campaign or evidence of vision/VLA latency improvement.

### TODOs 8–9 — denominator and selector audits

The three documented `*-fp32-linear.json` files contain **112 configurations**:
8 M=16 QPU cases, 32 M=64 QPU/hybrid cases and 72 single-row decode cases.
There are **10 supported wins and 102 slower cases**. All pass maximum error
<=1e-3; the historical win rule also requires median complete speedup >=1.05
over the faster measured NumPy/OpenBLAS or Torch reference. No historical
CI-based inconclusive category exists. Repeated shapes with different roles
count separately; per-role reruns and the 240-stage sweep are excluded.

Both min/max lengths are divisible by 64. At 4,194,048 elements, 65,532 stripes
permit twelve workers. At 4,194,240, 65,535 stripes have largest divisor five
among worker counts up to twelve, failing the implementation's >=6 cutoff.
Six is neither a demonstrated hardware requirement nor an established optimum.
No selector was changed and no forced-five-QPU speedup is claimed.

### November: clean installation and initial full reproduction

The artifact gained explicit assets, evidence inventory, integrity analysis,
fresh-run profiles and an isolated native preparer. Initial native preparation
took 443.7 s; upstream checkout/build and integration outputs occupied 275.7 MB
and 13.3 MB, excluding separately shared Git objects. FP32, public widened
INT16 and INT32 Pi smoke errors are zero. A customized 21-case workload had
maximum error 9.54e-6.

The reduced prompt follow-through passed six model checks and 560 dispatches,
but an MMU event during preflight rejected its entire latency campaign. A
separate two-pair cached stage completed its numerical/greedy/execution checks;
its apparently quiet logs did not yet verify repeated MMU logging. This is
bounded exercisability, not independent confirmation of small gains.

The first full 20-process/15-pair run measured M=129 **1.0167 [0.9843, 1.0567]**,
M=257 **1.0032 [0.9667, 1.0255]**, cached wall **0.9919 [0.9726, 1.0170]**.
All intervals span parity. Investigation found the integration lacked an
explicit Release build although upstream llama.cpp was Release; its build did
not match the historical optimized plugin. Repeated logging was also unverified.
The original records and retention fields remain unchanged and qualified.
A subsequent Release attempt was interrupted when the logging blind spot was
discovered, and is excluded rather than treated as a successful rerun.

### November: MMU observability, native bounds fixes and corrected runs

The installed kernel suppresses repeated MMU messages unless `debug_mmu` is
enabled. Earlier quiet logs cannot retrospectively establish fault-free work.
The old PTB client label alone cannot identify the originating userspace process.
Controlled runs now verify repeated logging, monitor/drain the stream, reject
errors and restore the original parameter. Private trace instances preserve
global tracing, desktop clients and per-CPU event-loss counters.

| Diagnostic kernel variant | Compute dispatches | Observed MMU faults | Model cases passed |
|---|---:|---:|---:|
| Original | 840 | 1080 | 6/6 |
| Final K16 prefetch corrected | 840 | 234 | 6/6 |
| Same correction plus allocation inventory | 840 | 234 | 6/6 |
| Prefetch and FP16 scale reads corrected | 840 | 0 | 6/6 |

The double-buffered stream prefetched an unused K16 chunk beyond the useful
reduction. It now re-reads the last valid chunk. A four-byte TMU read of the
last two-byte FP16 scale could cross its allocation; the fix reads its aligned
containing word and selects the required half. Three residual fault addresses
matched the ends of 147456-byte scale buffers. Numerical checks alone missed
these unused/outside-boundary loads. Traces have no lost events.

Six one-/two-K16-block boundary tests cover FP16, word and column scales. The
fix preserves tile geometry, numerical representation, accumulation order and
ownership, while refreshing source/program identities. Historical calibration
hash eligibility does not transfer to the corrected binaries.

The corrected Release full protocol uses verified repeated logging and the
original numerical/execution/environment gates:

| Boundary | CPU median ms | Candidate median ms | Speedup [95% interval] |
|---|---:|---:|---|
| Prompt M=129 | 2142.687 | 1995.482 | 1.0738 [0.9835, 1.0883] |
| Prompt M=257 | 4361.724 | 4230.528 | 1.0310 [1.0196, 1.1300] |
| Cached request wall, physical M=129 | 3143.907 | 3013.913 | 1.0431 [1.0231, 1.0504] |

Twenty prompt processes and 15 cached pairs pass all contracts with zero
observed kernel faults. Thirteen cached pairs favor the candidate; both losses
are included and all greedy outputs match. Prompt/cached stages cost 262.8 s
and 600.7 s including setup/preflights, about 14.4 minutes total. Maximum cached
process RSS is 4,405,002,240 bytes. M=129 remains inconclusive by interval;
M=257 is positive in this run; the cached outcome supports a modest benefit.
There is no automatic policy promotion or new independent validation claim.

Prepared GEGLU-to-Q8 and producer-plus-Q4-down were also rerun:

| M | Producer CPU/QPU ratio | Producer+down CPU/QPU ratio |
|---:|---:|---:|
| 65 | 0.9089 | 0.2183 |
| 129 | 1.0490 | 0.2414 |
| 257 | 1.1024 | 0.2621 |

Q8 bytes/scales match exactly; maximum down-output error is 9.54e-6. A useful
producer alone does not make the consumer sequence competitive. This is a
prepared operator comparison, not an independent residency ablation.

### TODO 10 and artifact/manuscript follow-through

October lacked the exact paper/source inputs. They were later supplied, so
that availability limitation is now historical. The official supplied PDF is
26 pages, SHA-256
`3bcc96f58f3b8b500fc8e89ff7c2b8e25bb5226dbf2a946159c7b75f587b6ad2`.
All 39 tables and five figures are mapped. This proves the local supplied
version's identity; it does not independently verify what HotCRP served to
each reviewer. Page references in the early draft must not be reused blindly.

Current archived-data analysis performs **117 default printed-value checks**,
or **123 with pinned COCO annotations**, with zero mismatches in the recorded
validation. An earlier revision checked 111 values. Static memory plans,
classification outcomes and SmolVLA errors are recomputed; optional COCO
annotations permit AP recomputation. Expensive quality intervals remain
preserved views. Indexing every table does not mean every supplemental cell
was recomputed, and archived-data agreement is not fresh hardware evidence.

The supplied `main.tex`, `main.bib` and five figures now include qualified
claims, prior-work attribution, the rebuttal/corrections text and a completed
artifact appendix. The original PDF and historical numerical tables are
preserved. The local Tectonic 0.17.0/acmart 2.19 build has a two-page AE on
pages 13–14, References on 15, no AE overfull boxes, and twelve main-body pages
under the same local toolchain. Different engines need not paginate identically.
Source hashes, draft PDF identity and the source/bibliography patch are retained.

The release uses an explicit file inventory, content version metadata,
per-file manifests/checksums and deterministic archive construction. It excludes
models, arbitrary `benchmark_runs/`, Git history and local configuration.
Extracted Git-free installation, portable smoke and offline analysis were
checked on ordinary disk; a 4 GiB RAM-backed temporary install failed while
copying Torch and is not hidden. Docker remains unbuilt/untested on the host.
Payload is roughly 210 MB before dependencies and external assets.

October controls had 21 passing portable tests. Current focused artifact
controls record 24 passes in 2.02 s. Changed Python files pass lint/format;
repository-wide lint passes, while 27 unchanged files require formatting.
The record does not claim all existing CI tests pass. Newer author-owned
software/docs are GPL-2.0-only; prior GPL/MIT notices and external asset terms
remain. Licensing/package regeneration did not rerun numerical campaigns.

Public deposit/DOI, anonymous publication, independent review, badge awards and
manuscript submission remain separate actions. The October opening's completed
upload sentence must not be used merely because local files are prepared.

## Reviewer-by-reviewer recap

Reviewer labels follow the supplied draft: R1=A, R2=B, R3=C, R4=D. Q labels
follow the actual question order; C/S labels organize additional comments and
suggestions. The tables below are a coverage ledger, not a <1000-word final reply.

### Reviewer 1 (A)

| Point | Work, result and explanation |
|---|---|
| Q1: convolution costs/optimizations | TODO 5 measures preparation/QPU/output terms for pointwise and dense 3x3; preparation dominates. Preserve the historical 0.13x/0.064x/0.012x slowdowns as distinct campaigns. Pointwise avoids window duplication but remains GEMM-backed; dense 3x3 materializes windows. New depthwise attempts reset/fail and are rejected. Direct/spatial remedies remain prospective. |
| Q2(a): FFN share | TODO 1 gives CPU-only shares 67.69%/66.51%, the two width-class component tables and actual finish timestamps. CPU completion dominates the integrated path. Keep its instrumentation and MMU qualifications. |
| Q2(b): model/prompt/cache sensitivity | One Gemma configuration, M=129/257, and the specified 512-prefix/128-suffix request are evaluated. Latest intervals differ by shape/campaign. No broad model, cache-size or long-generation sensitivity study was added. |
| Q3: energy | Earlier campaigns measured no energy. The 29 November addendum adds monitored-rail estimates, without demonstrating energy savings or measuring whole-board/input energy. |
| Q4: useful workloads/placement | Exact validated operation/shape/layout/representation/partition/revision records govern eligibility; unmatched cases use CPU. Selected projections/stages benefit; evaluated convolution, attention and small native nodes often favor CPU. The new screen establishes no promoted policy or unseen-shape predictor. |
| C1: Practical value | Evidence is a working native integration, complete-boundary measurements and identified limits, with modest cached-request benefit; it is not general QPU superiority. |
| C2: ResNet accuracy | Retain historical W8A8 top-1 loss 0.92 percentage points, interval [-1.44,-0.38], and top-5 loss 0.86 points. FP32 preserves the evaluated 5000 decisions. The new one-input timing does not change those accuracy results. |
| C3: reliability | Numerical passes did not catch the native GEMM overreads; November traces/fixes address those tested faults. Depthwise/SmolVLA failures remain unresolved; software recovery is not driver-hang recovery. |
| S1: thermals | Earlier campaigns used start-temperature/throttling guards only. The 29 November addendum adds bounded sustained-load thermal traces under automatic fan control; ambient temperature is unmeasured. |

### Reviewer 2 (B)

| Point | Work, result and explanation |
|---|---|
| Q1: benefit versus complexity | Historical M=129 savings are 70.051 ms full-prompt and about 116.732 ms cached, with ~201.5 MiB median RSS overhead. Latest corrected cached benefit is 1.0431x with interval above parity; 13/15 pairs favor it. Latest M=129 prompt interval spans parity. Deployment remains workload-dependent and opt-in. |
| Q2: numerical/stability issues | Preserve stride correction, six full-vocabulary gates, raw-logit differences and historical MMLU +0.10 pp [-0.20,+0.40]. Add the two November read-boundary fixes and verified logging. SmolVLA 1.56% NRMSE/0.999881 cosine fail its FP32 gates; resumed output does not establish serving reliability. |
| Q3: whole-model vision/VLA latency | TODO 7 supplies complete preprocessed-input-to-logit ResNet timing, CPU 87.047 versus QPU 344.726 ms, with passing checks. This is a slowdown on one repeated input. No production VLA timing or robot-success campaign was added. |

### Reviewer 3 (C)

| Point | Work, result and explanation |
|---|---|
| Q1: contribution beyond existing systems | Attribute established channel partition algebra and locality. The practical contribution is native VideoCore VII integration with production CPU_REPACK, width/stride separation, resident GEGLU-to-Q8 and ownership/numerical checks, evaluated through requests. |
| Q2: enablement | Supported implementation is distinct from automatic eligibility. Exact matching evidence is required; unknown configurations remain CPU. Changed program identities do not inherit historical calibration. No new automatic placement was enabled. |
| Q3: 3.31% versus 0.68% | Denominator growth alone cannot explain savings falling from 70.051 to 30.319 ms. TODO 1 measures CPU-dominated completion and increasing prep/join costs, without claiming to prove the historical difference. Report campaign-specific intervals, including latest M=129 parity and M=257 positive outcome. |
| C1: definitions | A candidate identifies implementation, shape/layout, precision, partition and revision. Exact-stripe means 64-value stripes plus the worker-count predicate; the second vector length fails >=6 workers, not divisibility by 64. |
| C2: design constants | Six is an implementation cutoff, not hardware necessity or optimum. One eighth is the fixed FFN fraction; recovered invalid screens do not establish its optimality. The corrected six-cell exploratory grid is fully disclosed. |
| C3: ablations | TODO 3 preserves all channels/arithmetic and exact candidate logits. Only serialization shows a clear penalty; compact-copy/residency intervals span parity. Credit the combined design without adding marginal effects. |
| S1: generality | Representation preservation, ownership and complete critical-path accounting can guide other systems. Hardware cutoffs, shapes, speedups and numerical tolerances do not transfer automatically. |

### Reviewer 4 (D)

| Point | Work, result and explanation |
|---|---|
| Q1: calibration, one eighth, rejected cases, FFN components | TODOs 1/2 provide all width-class terms, CPU shares, timestamps, rejected historical screens and the complete corrected grid. Numerical/execution checks pass, but no screen median reaches 1.05. Prepared Tables 26/27 exclude input preparation and cannot substitute for integrated calibration. |
| Q2: MTP decomposition | TODO 4 uses the actual production fixture and one-thread CPU_REPACK. Observable wait is 337.387 us within a 353.534 us graph, versus CPU 25.037 us. Device unpacking/arithmetic remain unisolated; graph/host differences are not pure quantizer cost. |
| Q3: mechanism credit | Matched full/compact/materialized/serialized medians are 2255.720/2225.862/2253.957/2974.337 ms, with six bitwise-identical candidate-logit checks per variant. Serialization is slower; independent positive reuse/residency effects remain unestablished. |
| C1: Practical benefit and threshold | Automatic placement requires median complete-request ratio >=1.05, bootstrap lower bound >1.0 and all numerical/execution/environment/memory/revision gates. It does not require the CI lower bound to exceed 1.05. Original gains and the new grid do not clear it. Latest M=129 median exceeds 1.05 but its interval crosses parity; M=257/cached medians are below 1.05. No policy is promoted. |
| C2: priorities and explained win/loss | Use integrated CPU/prep/join evidence, the serialization penalty, consumer-dominated producer/down sequence, preparation-heavy convolution, and the later traced overreads. Distinguish measured components from proposed dataflow or hardware remedies. |
| C3: headline/appendix support | The 2.30x result is SwiGLU 256x5632, CPU 4.190/QPU 1.821 ms, max error 2.86e-6; 1.920x bias+ReLU is separate. In the exact supplied PDF, stage Tables 9/10 are pages 15/16. The full table/figure map and AE integration now exist; verify the actual review upload before asserting prior reviewer access. Qualify SmolVLA, FFN shape/opt-in and whole-model scope in the source. |
| C4: prior work | Megatron-LM: FFN partition algebra; PowerInfer: CPU/GPU neuron execution; CoDL: operator-chain locality/data sharing; arXiv:2606.09905: earlier QPU substrate. Primary links are in REBUTTAL_NOTES.md; bibliography/source edits are in the manuscript patch. Do not claim those underlying ideas as new. |
| C5(a): CPU W8A8 | Optimized matching-contract performance control unavailable. Preserve the representation/placement confound; numerical INT32 oracles are not a substitute. |
| C5(b): fused bias+ReLU | TODO 6(b) shows fused Torch 4.908 ms versus QPU 5.732 ms, exact preflight outputs. Qualify the historical NumPy two-pass comparison. |
| C5(c): projection denominator | TODO 8 recovers 112 configurations, 10 supported wins and 102 slower cases under the historical median rule, with roles counted separately. The 240-stage sweep is a different campaign. |

## Quality, scope and claims to preserve

Historical MMLU evaluates 1000 fixed questions: CPU 36.2%, candidate 36.3%,
paired difference +0.10 pp [-0.20,+0.40], 99.2% answer agreement. ResNet FP32
preserves top-1/top-5 decisions on 5000 class-balanced derivative images;
W8A8 top-1/top-5 decline by 0.92/0.86 pp. These are historical task evaluations,
not new November dataset runs. Raw-output analysis and fixed manifest checks
are distinct from rerunning those tasks.

YOLOv8n on the 1000-image COCO subset retains effectively identical AP and
recall and 99.9957% detection agreement. The original paired AP bootstrap was
omitted due to its estimated cost. Later optional pinned-annotation AP
recomputation is archived-data analysis, not a new QPU inference campaign or a
retroactively supplied bootstrap interval.

SmolVLA's 100 completed observations/30000 action values give NRMSE 1.56%,
cosine 0.999881, MAE 0.00441, p99 error 0.174 and maximum 0.716. Its FP32 gates
are NRMSE <=1e-3 and cosine >=0.9999; both fail. Checkpointed resumes and
rejected nonfinite/hang attempts remain disclosed. A report's `valid_run`
can attest completed finite outputs/dispatches without a quality-gate pass.

Static SmolVLA projected RSS is 3.259 GiB FP32 versus 1.989 GiB W8A8, about
39% less. These are planner estimates, not measured peak memory or latency.
The earlier campaigns establish no energy savings, sustained thermal behavior, closed-loop robot success,
production VLA latency, broad model/cache sensitivity or long-generation
quality is established. Public INT16 still widens to validated INT32; packed
INT16 assembly remains quarantined, and `smul24` retains its signed-24-bit
operand contract.

## TODO completion and remaining actions

| TODO | Current status |
|---|---|
| 0: completed-action opening | Can summarize documented runs/source work; cannot claim anonymous upload, independent validation or submission. |
| 1: FFN breakdown | Completed October diagnostic, with instrumented boundary and MMU qualifications retained. |
| 2: split selection | Historical audit and corrected exploratory grid complete; no optimum or promotion established. |
| 3: mechanisms | Four matched variants complete; concurrency effect supported, separate positive reuse/residency gains unresolved. |
| 4: production MTP | Observable host/graph breakdown complete; in-kernel arithmetic versus format costs unresolved. |
| 5: convolution | Pointwise/dense breakdowns complete; depthwise rejected and unresolved. |
| 6: CPU controls | Fused FP32 CPU control complete; optimized exact-contract CPU W8A8 control omitted. |
| 7: whole model | One-input complete ResNet timing complete; production VLA timing omitted. |
| 8: denominator | Complete historical 112-case grid audited and exported. |
| 9: selector | Code/history rationale audited; no forced-five-worker performance claim. |
| 10: editorial/artifact | Local manuscript/bibliography/AE integration, evidence inventory and package checks complete. Review-upload identity, anonymous publication, public deposit and independent evaluation remain separate. |

The author explicitly allowed unavailable TODO portions to be omitted. They
remain limitations, not fabricated completions. Any final response should
replace conditional markers with verified results or the applicable fallback,
keep reviewer numbering and remain below the submission's 1000-word limit.
This longer recap is a source document for that editing step.

## Reproduction and follow-up entry points

Use [INSTALL.md](INSTALL.md), [asset identities](artifact/ASSETS.md) and
[HOWTO.md](HOWTO.md). The current consolidated runners supersede ad hoc local
paths in older logs. Models/datasets remain external inputs.

```bash
# Integrity and offline analysis; no new model inference.
uv run --locked python scripts/artifact.py verify
uv run --locked python scripts/reproduce_paper.py --output build/paper-analysis

# Inspect fresh-run plans before execution; acquire the requested assets first.
uv run --locked python scripts/artifact.py run paper --output build/new-paper-run
uv run --locked python scripts/artifact.py run rebuttal --output build/new-rebuttal-run

# --execute runs the selected plan; use new output directories.
uv run --locked python scripts/artifact.py run rebuttal \
  --only todo1,todo2 --output build/new-ffn-diagnostics --execute
```

`paper` covers full prompt/cached confirmation; `rebuttal` covers TODOs 1–9;
`quality` uses the documented fixed samples, with SmolVLA explicitly selected
rather than treated as an accepted default path. Hardware stages run
sequentially on an idle, reliably powered board. Record every failed,
inconclusive and successful attempt. Do not rerun merely to obtain a favorable
interval or transfer old calibration eligibility to a new kernel identity.

## 29 November addendum: monitored-rail power, energy and bounded thermals

This is a new author-run diagnostic requested after the original recap. It
addresses R1Q3 (energy) and R1S1 (thermals) within the available instrumentation.
It is separate from the October TODO campaign and November uninstrumented
latency confirmation. It changes neither their samples nor placement eligibility.
See the [report](experiment_logs/20261129-pmic-thermal/REPORT.md),
[machine-readable summary](experiment_logs/20261129-pmic-thermal/summary.json),
[protocol/reproduction commands](experiment_logs/20261129-pmic-thermal/METHOD.md)
and [thermal/power plot](experiment_logs/20261129-pmic-thermal/thermal-rail-power.pdf).

The Raspberry Pi's PMIC exposes paired output-rail current/voltage readings.
We summed their products and trapezoid-integrated timestamped samples at nominal
2 Hz, with interpolation at request boundaries and coverage/gap checks. These
are **uncalibrated monitored-rail estimates**, not input, whole-board or wall
power. EXT5V is voltage-only; no input-current measurement was invented.
Direct-5V/fan/USB loads and regulator losses are outside this sum. No external
power meter or ambient thermometer was connected. Sensor calibration and
systematic measurement error were not independently determined.

The primary study uses the corrected November binaries/model, four CPU threads,
one-eighth QPU channel split, three randomized process pairs, a resident
512-token prefix and repeated identical 128-token suffix requests with one
greedy output token. Before each request, prefix restoration prevents silent
suffix-cache reuse. Each fresh server has 30 seconds of resident idle, at least
120 seconds of repeated-request warmup and at least 300 seconds of measurement.
All three mandatory preflights passed, including the six full-vocabulary cases.
Every hybrid request validates M=129, 35 islands, 140 dispatches and zero fallback;
retained greedy output identities match across placements.

| M=129 primary metric | CPU_REPACK | CPU–QPU |
|---|---:|---:|
| Median process-mean request latency | 3172.505 ms | 3080.388 ms |
| Median request-window monitored-rail power | 7.864 W | 8.087 W |
| Median integrated monitored-rail energy per request | 24.899 J | 25.085 J |
| Median service-window monitored-rail energy per request | 27.383 J | 27.577 J |

There are 521 measured requests: 258 CPU and 263 hybrid. The latter account for
36,820 measured-window QPU dispatches. The request-latency ratio is 1.02990
(2.90% lower candidate latency), with paired process-block bootstrap interval
[1.02103, 1.03127]. The CPU/candidate rail-energy ratio is 0.99259, interval
[0.98310, 1.00268]. **This study does not demonstrate energy savings**: the
candidate's median estimate is slightly higher and the interval spans parity.
The service-window energy ratio is 0.99294, interval [0.98140, 1.00080], with
the same conclusion. Request energy excludes prefix restoration; service energy
includes restoration and between-request bookkeeping. Per-process aggregation
precedes bootstrapping; repeated requests are not independent statistical units.
Three process pairs provide exploratory evidence, not a precise population or
sensor-accuracy bound.

The warmup-inclusive primary peak is 77.10 C. All recorded throttle codes are
zero, with no new sticky voltage/throttle flags or observed GPU/MMU errors.
Repeated MMU logging was enabled and verified. Four of six blocks meet the
predeclared late-plateau criterion (last-180-second slope magnitude <=0.2 C/min
and three last-minute means within 1 C). Pair 2 CPU and hybrid slopes are
-0.258 and -0.237 C/min, so those blocks fail the criterion and remain retained.
No block was extended or rerun to force a plateau. Automatic fan control was
unchanged: primary CPU mean fan speeds are approximately 7841–8059 RPM versus
8439–8573 RPM for hybrid, so similar temperature is not evidence of equivalent
cooling demand. These are bounded observations under this cooler/policy, not
ambient-controlled thermal characterization or proof of uninterrupted serving
outside the observed duration.

The alternating logger-on/off pilot is retained separately. CPU unlogged/logged
latency ratio is 1.01263, while hybrid is 0.97986, showing percent-level observer
perturbation/variation. The sampler consumes approximately 1.16–1.23% of one CPU
core during primary blocks (about 0.3% of four-core capacity). No correction was
subtracted from measured energy or latency. This campaign's instrumented latency
must not replace the uninstrumented headline confirmation.

For R1Q3, the supported answer is that monitored-rail measurements now exist but
do not establish energy savings, and total-board/input energy remains unmeasured.
For R1S1, bounded sustained-load traces now exist without observed throttling;
fan policy, missing ambient measurement and unmet plateau criteria remain explicit.

The supplemental M=257 check completes one fresh process pair with a 256-token
suffix, the same prefix and controls, and 99 measured requests. CPU/hybrid mean
request latency is 5806.583/5732.030 ms;
monitored-rail power is 7.804/7.962 W;
rail energy is 45.312/45.640 J/request.
This descriptive pair has no confidence interval and demonstrates no energy
saving. Both late-plateau criteria fail (CPU slope +0.377 C/min, hybrid -0.223
C/min). Warmup-inclusive peaks are 77.10 C, throttle codes remain zero and
7,000 measured-window QPU dispatches complete without fallback. CPU/hybrid
retained output identities match for this input. The M=129 observer pilot is
not a workload-matched M=257 overhead test. Across both studies, 620 measured
requests and 43,820 measured-window QPU dispatches completed; numerical
preflights and wrapper controls passed, with no observed kernel/MMU errors.

The raw archive, source snapshots and provenance are retained with the report.
The original `ondemand` CPU governor, 2 GiB zram swap (unused) and `debug_mmu=N`
were restored afterward. New parser/integration tests pass (6 tests), changed
Python files pass lint/format, and no unrelated inference kernel was changed.
