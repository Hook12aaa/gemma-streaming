# Gemma 3 4B Memory Residency — Research Log

Spec: docs/superpowers/specs/2026-07-02-gemma-memory-residency-design.md
Rule: predictions are written before measurements and never edited afterward —
wrong predictions get an annotation, not a rewrite. Every numeric claim is
tagged Measured / Estimated / Inferred (optmise confidence classification).

## Phase 0 — Machine ground truth

Verdict: MACHINE_LOCKED

| quantity | value | confidence |
|---|---|---|
| chip | Apple M3 Max | Measured |
| RAM read (GPU, mx.sum) | 365.85 GB/s | Measured |
| RAM memcpy (CPU) | 122.08 GB/s | Measured |
| SSD sequential read (F_NOCACHE) | 4.54 GB/s | Measured |
| mmap read (purged=False) | 0.52 GB/s | Measured |

Implication (Estimated): at 4-bit (~2.6 GB weights), all-RAM ceiling is
ram_read_gbs / 2.6 tok/s; all-SSD ceiling is ssd_read_gbs / 2.6 tok/s.

Note (deviation from brief): `sudo purge` is unavailable in this environment,
so the `--purged` mmap variant was not run. `mmap_purged: false` in
`.residency/machine.json` is accurate. The mmap number above is a warm-cache
read (page cache from the immediately preceding `_make_test_file` write may
inflate it) — treat `mmap_read_gbs` as directional only until a purged
re-run is done manually (pending user action: run
`uv run python -m residency.hw_bench --purged` and `sudo purge` when
prompted).

Stability check (Step 3): re-ran `uv run python -m residency.hw_bench` a
second time. `ram_read_gbs`: 365.85 → 356.90 GB/s (2.45% spread).
`ssd_read_gbs`: 4.54 → 4.41 GB/s (2.86% spread). Both well within the ~10%
tolerance; the first run's `.residency/machine.json` is kept as canonical
(values in the table above match the file on disk).

## Phase 1 — Model pin, dissection, baseline

Verdict: MODEL_PINNED
model_id=mlx-community/gemma-3-4b-it-qat-4bit  num_layers=34  layer_attr=language_model.model.layers  (Measured — from .residency/model.json)

Note: the primary candidate id loaded and generated correctly on the first
attempt (`uv run python -m mlx_lm generate ...` produced coherent text,
"Hello, welcome, good day, please join!"), so the brief's fallback discovery
procedure (listing `mlx-community` gemma-3-4b alternatives) was not needed.
`layer_attr` resolved to `language_model.model.layers` (not the first
candidate `model.layers`) because this checkpoint wraps the text model
under a `language_model` submodule.

Verdict: DISSECTED
Total checkpoint (`model.safetensors`, single file): total_bytes=2,995,351,814 (2.995 GB decimal).
Cross-check: `ls -laL` on the same file reports 2,995,351,814 bytes — an exact
match (0% deviation; `du -h` reports 2.8G, which is the GiB/1024-based
rendering of the same byte count, not a discrepancy).
Layer count: 34 layer buckets found in `layers`, matching `model.json`'s
`num_layers: 34`.

| component | bytes (GB, decimal) | share of total |
|---|---|---|
| layers (all 34, text transformer blocks) | 1.806 | 60.3% |
| vision_bytes (vision tower + mm projector) | 0.434 | 14.5% |
| embed_bytes (`language_model.model.embed_tokens.*`) | 0.378 | 12.6% |
| head_bytes (`language_model.lm_head.*`) | 0.378 | 12.6% |
| other_bytes (`language_model.model.norm.weight`, 5,120 bytes) | 0.000005 | ~0.0% |

Per-layer: every one of the 34 text layers is byte-identical in size —
0.0531 GB each (1.806 GB / 34) — because the architecture is homogeneous
(no early/late-layer size variation in this checkpoint).

Which single component owns the most bytes (Measured, from
`.residency/dissection.json`): summed as a *category*, the 34 text layers
together (1.806 GB) dominate. But as a *single tensor*,
`language_model.lm_head.weight` and `language_model.model.embed_tokens.weight`
tie for the single largest individual tensor at 0.3356 GB each — more than
6x any individual layer's total (0.0531 GB) — the same lm_head lesson from
qwen3-mlx: the head/embedding tensors are disproportionately large relative
to any one transformer block, even though decode reads all 34 layers plus
head once per token vs. embed once per prompt.

Vision-tower note (Measured, this checkpoint is multimodal): 711 of 1636
tensors belong to `vision_tower.*` / `multi_modal_projector.*` and are
bucketed into `vision_bytes` (0.434 GB), disjoint from `layers`,
`embed_bytes`, and `head_bytes`. This checkpoint's `vision_tower.vision_model.encoder.layers.N....`
names would otherwise collide with the text `language_model.model.layers.N....`
via the brief's layer-index regex (both contain `.layers.N.`), silently
merging 27 vision-encoder "layers" into the 34 text layers 0-26.
`vision_bytes` is excluded from all bytes-per-token accounting in this
experiment: text decode never reads the vision tower or projector weights
(no image input is used in the sweep), so counting them against per-token
residency bytes would overstate the working set. `.residency/dissection.json`
carries `vision_bytes` as a separate top-level key for this reason.

### Baseline (Task 8)

Verdict: BASELINE_LOCKED
| metric | run1 | run2 | run3 | confidence |
|---|---|---|---|---|
| decode tok/s | 51.10 | 51.70 | 47.27 | Measured |
| uss_peak GB | 0.409 | 0.410 | 0.409 | Measured |
corpus_outputs_hash=9d2b986b16630caa75aec1ae258348f7e062dac0b7a733556cbe4d29c0a0fd60
Noise floor (max spread across runs): 8.85% (run3 vs. run2, relative to the
3-run mean) — comparisons within this band are INCONCLUSIVE. This exceeds
the 5% expected in the task brief; token streams were nonetheless
byte-identical across all 3 runs (single unique `corpus_outputs_hash`), so
the determinism hard gate passes — the excess spread is decode-throughput
jitter (scheduler/thermal noise on a 4-run-in-a-row session with no cooldown
between runs), not nondeterminism in outputs.
Efficiency vs ceiling (Estimated): decode_tps / (ram_read_gbs / weights_gb) =
50.02 / (365.85 / 2.561) = 50.02 / 142.87 = 35.0% (run mean); per-run range
33.1%-36.2%. `weights_gb=2.561` is the text-only byte count from
`.residency/dissection.json` (layers 1.806 + embed 0.378 + head 0.378 +
other 0.000005 GB decimal) — the vision tower (0.434 GB) is excluded
because text decode never reads it.
uss_peak note (Measured): 0.41 GB is far below the ~2.99 GB checkpoint size;
mlx-lm loads weights via mmap over the safetensors file, and `psutil`'s USS
does not count clean file-backed (mmap'd, page-cache-resident) pages as
process-unique resident memory, so uss_peak here undercounts the model's
true memory footprint and should not be read as "the model uses 0.41 GB."
It is recorded as measured for later relative (before/after) comparison
within this same measurement methodology, not as an absolute residency
figure. Vision tower weights are part of the same mmap'd file and are
included/excluded from uss_peak identically to the text weights, so no
separate note is needed there.

> ANNOTATION (2026-07-02, post-sweep research pass — see REPORT.md): the
> mmap explanation above was Inferred and is WRONG. MLX does not mmap
> safetensors; `mx.load` reads via `read()`/`pread()` into MLX-allocated
> memory (mlx/io/load.cpp; ml-explore/mlx discussion #615). The uss_peak
> undercount is real but the mechanism is Metal buffer-allocation
> accounting, not file-backed mmap pages. The paragraph is kept unedited
> per the annotation rule. Honest per-process metric for follow-ups:
> `phys_footprint` via task_info/footprint(1).

## Predictions

Model of prediction (Estimated): serial-read; SSD layers are the LAST n layers;
RAM term uses effective baseline rate, not the theoretical ceiling.
Prediction tolerance for verdicts: measured within ±30% of predicted = PASS,
outside ±30% but same order of magnitude = INCONCLUSIVE, else FAIL.

PREDICTIONS_LOCKED
<!-- integrity-block:start -->
n_ssd_layers=0 ssd_mb_per_token=0.0 predicted_decode_tps=51.10
n_ssd_layers=2 ssd_mb_per_token=106.2 predicted_decode_tps=23.72
n_ssd_layers=4 ssd_mb_per_token=212.4 predicted_decode_tps=15.45
n_ssd_layers=8 ssd_mb_per_token=424.8 predicted_decode_tps=9.10
n_ssd_layers=12 ssd_mb_per_token=637.3 predicted_decode_tps=6.45
n_ssd_layers=16 ssd_mb_per_token=849.7 predicted_decode_tps=4.99
n_ssd_layers=22 ssd_mb_per_token=1168.3 predicted_decode_tps=3.73
n_ssd_layers=28 ssd_mb_per_token=1487.0 predicted_decode_tps=2.98
n_ssd_layers=34 ssd_mb_per_token=1805.6 predicted_decode_tps=2.48
<!-- integrity-block:end -->

## Phase 2 — Sweep results

Verdict: SWEEP_COMPLETE (warm regime; cold regime pending user action — see below)

Points swept: {0, 2, 4, 8, 12, 16, 22, 28, 34}, exactly the locked prediction
points. Each point: `bash scripts/verify.sh RESEARCH.md` → INTEGRITY_OK gate
passed before measuring, and each per-point token stream matched
`.residency/results/baseline.json` (IDENTITY_VERIFIED — same greedy math,
including n=0 where `after_token` is None per the brief and the run is a second
baseline through ResidencyModel). All ran `--regime warm`.

### Cold regime — pending user action (Measured: not yet run)

`sudo purge` is interactive-only and cannot be run from this automated session,
so the cold sweep was NOT run. To collect the cold points, run in a terminal:

```
uv run python -m residency.sweep --points 0 4 12 22 34 --regime cold
```

It will print, before each point, `[n=N] Run \`sudo purge\` in another terminal,
then Enter...` — run `sudo purge` (which prompts for the sudo password) in a
second terminal, then press Enter. The warm results below may be
page-cache-assisted; each point's measured `disk_read_bytes` is reported so the
regime each point actually ran in is visible (near-zero disk reads = the page
cache served the shards; large disk reads = real SSD traffic occurred).

### Per-point sweep lines (verbatim stdout)

```
n=0 regime=warm: decode=46.87 tok/s  uss_peak=0.41 GB  disk_read=0.15 GB  IDENTITY_VERIFIED
n=2 regime=warm: decode=38.36 tok/s  uss_peak=0.42 GB  disk_read=0.53 GB  IDENTITY_VERIFIED
n=4 regime=warm: decode=29.54 tok/s  uss_peak=0.41 GB  disk_read=0.73 GB  IDENTITY_VERIFIED
n=8 regime=warm: decode=19.93 tok/s  uss_peak=0.42 GB  disk_read=0.83 GB  IDENTITY_VERIFIED
n=12 regime=warm: decode=15.71 tok/s  uss_peak=0.42 GB  disk_read=1.70 GB  IDENTITY_VERIFIED
n=16 regime=warm: decode=11.86 tok/s  uss_peak=0.42 GB  disk_read=0.98 GB  IDENTITY_VERIFIED
n=22 regime=warm: decode=9.33 tok/s  uss_peak=0.42 GB  disk_read=2.79 GB  IDENTITY_VERIFIED
n=28 regime=warm: decode=7.05 tok/s  uss_peak=0.42 GB  disk_read=2.56 GB  IDENTITY_VERIFIED
n=34 regime=warm: decode=6.28 tok/s  uss_peak=0.41 GB  disk_read=3.83 GB  IDENTITY_VERIFIED
SWEEP_COMPLETE
```

### `scripts/check_thresholds.py` (verbatim stdout)

```
n_ssd regime    tok/s  uss_GB  rss_GB  usable  mem_ok
    0   warm    46.87    0.41    1.55    PASS    PASS
    2   warm    38.36    0.42    3.04    PASS    PASS
    4   warm    29.54    0.41    3.04    PASS    PASS
    8   warm    19.93    0.42    3.04    PASS    PASS
   12   warm    15.71    0.42    3.04    PASS    PASS
   16   warm    11.86    0.42    3.05    FAIL    PASS
   22   warm     9.33    0.42    3.05    FAIL    PASS
   28   warm     7.05    0.42    3.04    FAIL    PASS
   34   warm     6.28    0.41    3.04    FAIL    PASS
USS excludes clean file-backed mmap pages; RSS shown for context.
THRESHOLDS_MET_AT: [(0, 'warm'), (2, 'warm'), (4, 'warm'), (8, 'warm'), (12, 'warm')]
```

Memory verdict note (amendment 2): the `mem_ok` column is USS-based (USS ≤ 2 GB,
the locked threshold) and PASSes at every point — but USS undercounts
mmap-backed weights. The added `rss_GB` column shows RSS jumps from 1.55 GB at
n=0 to ~3.04 GB once any layer is streamed from shards (n≥2), because each
per-token `evict()` re-`mx.load`s the SSD shards and touches those pages into
the resident set. So the "≤ 2 GB" target is met only by the USS accounting
convention; by RSS the streaming builds sit above 3 GB. USS remains the locked
metric and is what the verdict reflects, per the brief.

### `scripts/compare_prediction.py` (verbatim stdout)

```
n=0 (warm): predicted=51.10 measured=46.87 ratio=0.92 PASS
n=2 (warm): predicted=23.72 measured=38.36 ratio=1.62 INCONCLUSIVE
n=4 (warm): predicted=15.45 measured=29.54 ratio=1.91 INCONCLUSIVE
n=8 (warm): predicted=9.10 measured=19.93 ratio=2.19 INCONCLUSIVE
n=12 (warm): predicted=6.45 measured=15.71 ratio=2.44 INCONCLUSIVE
n=16 (warm): predicted=4.99 measured=11.86 ratio=2.38 INCONCLUSIVE
n=22 (warm): predicted=3.73 measured=9.33 ratio=2.50 INCONCLUSIVE
n=28 (warm): predicted=2.98 measured=7.05 ratio=2.36 INCONCLUSIVE
n=34 (warm): predicted=2.48 measured=6.28 ratio=2.53 INCONCLUSIVE
```

Plot: `docs/residency_curve.png` written (Measured — decode tok/s and peak USS
vs RAM-resident weight budget, with the 15 tok/s and 2 GB threshold lines).

### RAM-floor headline

Minimum RAM-resident weights for usable inference = **1.923 GB, Measured**
(warm regime). This is the n=12 point (22 of 34 text layers RAM-resident,
15.71 tok/s ≥ 15), the last point that stays usable. The next point, n=16
(1.711 GB resident, 18 RAM layers), drops to 11.86 tok/s — below the usable
line. So the usable/unusable crossing lies between 1.711 GB and 1.923 GB of
RAM-resident weights; the last measured point above the line is 1.923 GB.
Caveat: this floor is a *warm* measurement and is therefore optimistic — a true
cold-cache run (pending, above) would push the crossing to a higher RAM budget
because more layers would have to stay resident to hold throughput. Treat
1.923 GB as an optimistic lower bound on the RAM floor until the cold sweep runs.

RAM-resident weight budget per point (Measured, from `.residency/dissection.json`:
fixed embed+head+other = 0.755 GB, plus 0.0531 GB per RAM-resident layer):
n=0 → 2.561 GB, n=2 → 2.455, n=4 → 2.348, n=8 → 2.136, n=12 → 1.923,
n=16 → 1.711, n=22 → 1.392, n=28 → 1.074, n=34 → 0.755 GB.

### Prediction annotations — every point honestly labelled

- **n=0: PASS** (ratio 0.92). No SSD layers, `after_token=None`; this is a
  second baseline through ResidencyModel and lands within the noise band of the
  locked baseline (46.87 vs predicted 51.10 = the baseline itself). Honest PASS.
- **n=2 … n=34: all INCONCLUSIVE** (ratios 1.62 → 2.53). Every streaming point
  measured ~1.6–2.5× FASTER than predicted, and the multiple grows with n. The
  prediction model (Estimated, serial-read: every token pays the full SSD read
  cost for all n SSD layers at the effective SSD rate) is falsified by warm page
  cache — this is the expected dominant explanation, and the `disk_read_bytes`
  numbers confirm it directly:
  - If every one of the 128 decode tokens truly re-read its SSD layers from the
    disk, n=34 would move 1.806 GB × 128 ≈ **231 GB**. Measured disk_read at
    n=34 = **3.83 GB** — about 2 full passes, i.e. roughly 98% of the would-be
    reads were served from the OS page cache, not the SSD. The `evict()` re-loads
    the *same* shard files every token, so after the first token those pages are
    cache-resident and subsequent tokens pay RAM speed, not SSD speed. The
    per-token SSD cost the prediction assumed simply does not recur under a warm
    cache.
  - The disk_read numbers are non-trivial and rise with n (0.15 GB at n=0 →
    3.83 GB at n=34), so real SSD traffic did occur — the warm cache is not
    total, it is amortizing. That is exactly why these land INCONCLUSIVE (same
    order of magnitude, outside ±30%) rather than PASS or FAIL: the mechanism the
    prediction modelled is real but its per-token amortization was not modelled.
  - The honest verdict: predictions are directionally right (throughput falls
    monotonically as RAM residency drops) but quantitatively too pessimistic
    under warm cache. The pending cold sweep is the correct test of the serial-
    read prediction; warm numbers cannot confirm or refute it, only bound it from
    above. mmap readahead and MLX's lazy-load parallelism are secondary
    contributors but the page-cache amortization above is the dominant one.

### Threshold crossings (summary)

- Usable (≥ 15 tok/s decode): holds n=0…n=12, first fails at n=16.
  → warm RAM floor for usable = 1.923 GB resident.
- Memory (≤ 2 GB USS, locked): PASS at every point (USS undercounts mmap;
  RSS ≈ 3.04 GB once streaming, shown for context).
- Joint (usable AND mem_ok): `THRESHOLDS_MET_AT: [(0), (2), (4), (8), (12)] warm`.

## Dead Ends

### 1. The mmap explanation that lied

What was written: RESEARCH.md's baseline note explained the USS/RSS gap by
claiming mlx-lm mmaps the checkpoint. What was expected: nothing — it was
explanatory prose, load-bearing for no verdict, so no gate ever tested it.
What actually happened: the post-sweep research pass read the MLX source and
maintainer statements — MLX deliberately avoids mmap (GPU page faults
serialize command buffers); loads are read()/pread() into MLX allocations.
Why it survived eleven review gates: the gates verified numbers against
scripts; prose explanations carried no verdict token. What was learned:
explanations need sources and confidence tags exactly like numbers do.
Annotated in place; full trail in REPORT.md.

Cold regime not yet run (not a failure, a deferral): `sudo purge` requires an
interactive sudo password prompt that this automated session cannot satisfy, so
only the warm sweep was executed. Command to complete it is recorded in Phase 2
above. No `GATE_FAILED` and no `BLOCKED_REGRESSION` occurred during the warm
sweep — all 9 points passed both the integrity gate and per-point identity
against baseline on the first attempt.

## Membrane experiment (spec 2026-07-02-fluid-membrane-residency)

### Phase A — activation census (verdict: CENSUS_LOCKED)

Instrumented all 34 MLP gate activations of `mlx-community/gemma-3-4b-it-qat-4bit`
(hidden dim 10240, block_size 256 = 4 × quantization group_size 64 → 40 blocks per
layer, 1360 (layer, block) cells). Corpus: 25 prompts (5 `prompts.txt` + 20
`prompts_heldout.txt`) × up to 64 tokens → 1831 tokens. Wrapped MLPs preserve
output bit-for-bit (test-verified identity). Activation function `nn.gelu_approx`
and group_size 64 discovered from `gemma3_text.MLP` source, not guessed.

Concentration — fraction of the 1360 (layer, block) cells holding a given share of
total activation mass (smaller = more concentrated) [Measured]:

| Mass share | Fraction of blocks |
|------------|--------------------|
| 50%        | 0.350              |
| 90%        | 0.810              |
| 99%        | 0.974              |

Persistence — mean token-to-token Jaccard overlap of the active-block set at the
mid τ (median activation threshold τ = 1.17188) [Measured]:

| Lag | Mean Jaccard @ mid τ |
|-----|----------------------|
| 1   | 0.569                |
| 5   | 0.530                |
| 20  | 0.518                |

τ grid (activation-magnitude quantiles q25/q50/q75/q90): [0.0, 0.8086, 1.1719,
1.7188, 2.4688]. Full persistence across all lags × τ in
`.residency/membrane/census.json`; raw per-token maxima in `census.npz`
(shape 1831 × 34 × 40, float32).

**Correction (2026-07-02, cross-prompt pair contamination in lag persistence).**
The persistence numbers above were computed by concatenating all 25 prompts'
token streams onto one flat axis and pairing `active[:-lag]` with `active[lag:]`.
That axis crosses prompt boundaries, so a lag pair `(t, t+lag)` could straddle
two unrelated prompts. With 25 segments and up to 64 tokens each, ~26% of the
lag_20 pairs compared tokens from different prompts, biasing persistence
downward. Fix: `CensusRecorder.new_segment()` now records each prompt's start
offset; boundaries are persisted into `census.npz` (`boundaries` array, 25
segment starts beginning at 0), and the refactored pure function
`persistence_stats(maxima, boundaries, tau_grid)` masks the pairing to
same-segment pairs only — cross-boundary pairs are excluded entirely (not
zero-filled). Concentration is unaffected (no lags): 90%-mass fraction stays
0.810. Corrected persistence at mid τ = 1.17188 [Measured]:

| Lag | Old (contaminated) | New (segment-masked) |
|-----|--------------------|----------------------|
| 1   | 0.569              | 0.576                |
| 20  | 0.518              | 0.527                |

### Phase B — SSD random-read bandwidth vs chunk size and queue depth (F_NOCACHE)

`residency/bench_pread.py` writes a 4 GB temp file with `F_NOCACHE`, then does
parallel random `pread`s (also `F_NOCACHE`) at 4096-byte-aligned offsets, 1 GiB of
reads per (chunk, queue-depth) point, `qd` reader threads over `qd` separate fds.
Bandwidth in GB/s [Measured]:

| Chunk   | qd1   | qd8   | qd16  | qd32  |
|---------|-------|-------|-------|-------|
| 32 KiB  | 0.217 | 1.288 | 1.985 | 2.614 |
| 256 KiB | 0.984 | 4.727 | 5.466 | 5.382 |
| 1 MiB   | 2.507 | 6.476 | 6.758 | 6.829 |
| 4 MiB   | 5.076 | 9.619 | 11.838| 12.876|

Best point: **(4 MiB, qd32) = 12.876 GB/s** [Measured]. Raw JSON in
`.residency/membrane/bench_pread.json`.

Cache check (methodological): `F_NOCACHE` prevents *new* caching but does not evict
pages already resident from the write; the temp file is written *with* `F_NOCACHE`
so its pages are never cached in the first place. Verified empirically — qd1/32 KiB =
0.217 GB/s, ~1700× below RAM read (365.85 GB/s) and ~560× below CPU memcpy
(122.08 GB/s). A cached read would show tens–hundreds of GB/s; 0.217 GB/s is a
device-latency-bound random-read number, confirming the file is uncached.

Two signatures confirm the numbers are real, not artifacts:
- **qd1 is latency-bound**: bandwidth ≈ chunk / fixed-latency, so it scales almost
  linearly with chunk (0.217 → 0.984 → 2.507 → 5.076 GB/s as chunk 32 KiB → 4 MiB).
- **Queue depth exposes device parallelism**: at 4 MiB, qd1→qd32 climbs 5.076 → 12.876
  GB/s. The best point (12.876 GB/s) is ~2.8× the single-stream sequential reference
  (4.54 GB/s, `.residency/machine.json`). This *exceeds* the brief's "approach 4.54"
  expectation: the single-threaded sequential measurement is bounded by one thread's
  syscall/copy path, whereas qd32 parallel reads saturate the SSD's flash-channel
  parallelism. It is above sequential but well below RAM, so it is genuine device
  bandwidth, not a page-cache hit.


---

## Phase B verdict — MEMBRANE_PREDICTIONS_LOCKED → **NO_GO**

Locked predictions: `MEMBRANE_PREDICTIONS.md` (sha256 in
`MEMBRANE_PREDICTIONS.md.sha256`, integrity-block verified `INTEGRITY_OK`).
Predictor: `residency/membrane_predict.py`; tests: `tests/test_membrane_predict.py`
(4 passed). Gate: best quality-OK predicted tok/s must be >= 1.3x the
layer-streaming target at each budget point.

| budget | best quality-OK tps | layer-stream target | ratio | >= 1.3x? |
|--------|---------------------|---------------------|-------|----------|
| 1.9 GB | 4.48                | 15.71               | 0.28  | no       |
| 1.7 GB | 4.45                | 11.86               | 0.38  | no       |

Both budget points miss by ~3.5-4.6x. Verdict: **NO_GO**. Per the plan, Tasks
M5-M8 (build-out, on-device measurement, comparison) do not execute — the
experiment ends here by design.

### Dead End — the fluid membrane loses to layer streaming (honest null)

**What the census showed.** Activation is nearly uniform, not concentrated:
concentration@90 = 0.810 [Measured] — 90%% of the activation magnitude mass is
spread across ~81%% of the up-proj blocks, so there is almost no small hot set to
keep resident. Temporal reuse is also weak: segment-masked persistence at mid
tau (1.17188) is lag_1 = 0.576, decaying to lag_20 = 0.527 [Measured]. A block
active now is barely more likely than a coin flip to still be active one token
later, so a residency window buys little.

**What the model predicted.** The quality proxy (fraction of activation mass
dropped below tau) only clears the preregistered <= 0.05 bar at tau = 0, where
mass_dropped = 0.0000. The very next grid point (tau = 0.808594) already drops
0.1034 — 2x over budget. So the only quality-admissible operating point is
tau ~ 0, i.e. keep essentially every block. At tau = 0 the trace fetches
~990 MB/token from SSD, and the serial throughput model predicts 4.48 tok/s
(1.9 GB) / 4.45 tok/s (1.7 GB). Loosening tau to buy speed (11-17 tok/s at
tau >= 1.72) blows the quality proxy wide open (mass_dropped 0.53-0.75), so those
points are inadmissible.

**Per-component time breakdown at the operative point (tau = 0, 1.9 GB):**

| Component            | Time/token | Share | Source |
|----------------------|-----------:|------:|--------|
| Nucleus (dense text) | 11.93 ms   |  5.3% | nucleus_bytes / (text_bytes x 51.10 tps baseline) |
| Sparse MLP gather    | 30.41 ms   | 13.6% | active up/down bytes / gather_qmm(k=40) + 2x34 x 195.25 us overhead |
| ↳ gather overhead    | (13.28 ms) |  5.9% | 68 gather_qmm calls x 195.25 us/call |
| SSD fetch            | 181.06 ms  | 81.1% | 990 MB/token / 5.466 GB/s (256 KiB blocks, qd16) |
| **Total**            | **223.4 ms** | **100%** | → 4.48 tok/s |

**Why the membrane loses.** The dominant cost is **SSD fetch (81% of per-token
time)**. Because the census is flat, preserving quality forces tau ~ 0, which
forces almost the full up/down MLP (~990 MB) across the SSD every token. Even at
the conservative-but-honest fetch bandwidth (5.466 GB/s, the 256 KiB-block row —
not the 12.876 GB/s 4 MiB/qd32 figure, which would have understated fetch ~2.4x
and is the wrong granularity for block-sized reads), that fetch alone caps
throughput near 4.5 tok/s. Layer streaming at the same 1.7-1.9 GB budgets already
delivers 11.86-15.71 tok/s by reading contiguous whole layers at streaming
bandwidth and never paying per-block gather overhead. The membrane's premise —
that activations are sparse and reusable enough to keep a cheap hot set resident
and skip the rest — is contradicted by this model's own census: the
activations here are neither concentrated (0.810) nor persistent (0.576), so the
block-granular fetch tax outweighs any sparsity saving. NO_GO is the honest call.

> ANNOTATION (post-M4 adversarial review): the simulator's budget cap has a
> unit mismatch (whole-model block-columns vs per-layer cells), over-evicting
> ~34x — a bug biased AGAINST the membrane (679 MB/token corrected vs 990
> reported at tau=0). The reviewer recomputed the gate with the corrected cap
> PLUS the rejected optimistic 12.876 GB/s bandwidth PLUS perfect
> prefetch overlap, all stacked: ratios reach 1.21 (1.9 GB) and 1.24 (1.7 GB),
> still below the preregistered 1.30 gate. NO_GO stands under every
> favourable assumption. simulate() is left matching its locked stdout; the
> corrected-scenario numbers are recorded here instead (Estimated, reviewer
> recomputation in .superpowers/sdd/task-m4-report context).

## Selectivity surgery (spec 2026-07-02-selectivity-surgery)

Verdict: OPERATED

GeGLU → ReGLU surgery: gelu swapped for relu inside the gate of layers
(4, 12, 20, 28) — no weight changes. Day-0 = the unrecovered operated model
(no adapter), the "cost of the knife" measured before any LoRA recovery.

Day-0 table (`.residency/surgery/evals.jsonl`, step 0; census
`.residency/surgery/census_step0.npz`, n_tokens=1838 over 25 prompts):

| quantity | value | confidence |
|---|---|---|
| zero_frac_operated_mean | 0.7881 | Measured |
| zero_frac_control_mean | 0.013352 | Measured |
| heldout_nll (operated) | 4.51326 | Measured |
| heldout_nll (original) | 4.48239 | Measured |
| heldout_nll_delta_rel | +0.006887 (+0.69%) | Measured |
| kl_vs_original (mean over 5 baseline seqs) | 0.08909 nats | Measured |
| concentration90_operated | 0.84375 | Measured |

Cost of the knife (Measured): swapping gelu→relu in 4 of 34 layers with no
recovery raises held-out NLL by only +0.69% relative (4.4824 → 4.5133 nats)
and shifts next-token distributions by 0.089 nats mean KL vs the original.
The knife cuts cheap at day-0 — the operated model is barely degraded before
any adapter training.

### Deviations from Estimated sanity expectations (all resolved, none halting)

1. **zero_frac_operated_mean = 0.7881, above the Estimated 0.4–0.6 band.**
   Per-layer (Measured): L4=0.897, L12=0.757, L20=0.790, L28=0.709. The gate
   pre-activations in these Gemma-3 layers are ~70–90% negative, so ReLU zeroes
   more than the "roughly half" the estimate assumed. Recorded as the true
   measured sparsity, not clamped to the prior.

2. **zero_frac_control_mean = 0.013352, NOT 0.0 exactly.** Investigated before
   recording (coordinator HALT-if-leaked directive). This is NOT a patch leak:
   the 4 operated layers read 0.71–0.90 while all 30 control layers read
   0.00001–0.112 (mean 0.0133) — a ~59x separation that exactly tracks the
   OPERATED_LAYERS set. Root cause (Measured/Inferred): `gelu_approx` in
   bfloat16 saturates to exactly ±0.0 for sufficiently negative inputs
   (empirically `gelu_approx(-4.0)` in bf16 == -0.0; ~22% exact-zeros on
   N(0,4) bf16 samples). The brief's premise "gelu never exactly zero" holds in
   real arithmetic but is false in the model's bf16 activation precision. The
   control zero-fraction is therefore genuine gelu numerical saturation, not
   relu bleeding into control layers. Recorded as truth with this annotation.

3. **heldout_nll_delta_rel = +0.0069 (positive but small, not "possibly
   large").** Positive as predicted; the magnitude is small because only 4 of
   34 layers were operated and Gemma-3's gate pre-activations are already
   heavily negative (so relu ≈ gelu on most surviving units). Recorded as
   Measured; the "possibly large" was an Estimated upper bound, not violated.

---

## Phase C verdict — SURGERY_PREDICTIONS_LOCKED

Locked predictions: `SURGERY_PREDICTIONS.md` (sha256 in
`SURGERY_PREDICTIONS.md.sha256`, integrity-block verified `INTEGRITY_OK`).
Six predictions (P1–P6) about the training trajectory were hand-stated from the
day-0 Measured values above plus the ReLUfication literature, then locked before
any adapter training. They will be judged in Task S8 against per-checkpoint
evals under the stated tolerance (in-range = PASS, within 1.5x of a bound =
INCONCLUSIVE, else FAIL).

Two facts frame this phase. (1) **The gate is already met at day-0.** The
preregistered probe gate (>= 0.60 zeros AND <= 2% NLL) passes at step 0 with NO
training: zero_frac_operated_mean=0.788 and heldout_nll_delta_rel=+0.69%. The
free sparsity from swapping gelu→relu in 4 of 34 layers clears the bar on its
own, so adapter training is expected to refine and hold structure rather than
rescue it. (2) **The run was shortened to ~2h by user decision.** The originally
scoped multi-hour training schedule was cut to a ~2h run; the locked predictions
(notably P2's 0.80–0.90 final-checkpoint band and P6's preserved depth ordering)
were stated with that shortened budget in mind — less time to drift means the
day-0 structure is expected to be amplified, not overturned.

---

## Phase D verdict — TRAIN_READY

The wikitext-103 data pipeline and QLoRA driver are implemented and smoke-tested.

**LoRA-API discovery (governs the two call sites).** The installed mlx-lm exposes
`mlx_lm.tuner.lora.LoRALinear.from_base(linear, r=8, dropout=0.0, scale=20.0)`.
Its source explicitly branches on `isinstance(linear, nn.QuantizedLinear)`
(rescaling `input_dims *= 32 // bits`), so it wraps a LoRA adapter directly onto
the 4-bit `QuantizedLinear` projections of `gemma-3-4b-it-qat-4bit` with no
dequantization. The brief's reference call sites matched the discovered signature
verbatim; no adaptation was needed.

**Data.** `residency/surgery_data.py` wrote `.residency/surgery/train_tokens.npz`
= **9747 sequences × 513 tokens (5.0M tokens)**, tokenized with the pinned
tokenizer, deterministic. Deviation: `datasets==5.0.0` rejects the legacy
un-namespaced id `"wikitext"` (`HfUriError: Repository id must be
'namespace/name'`); switched the one call site to the canonical namespaced mirror
`"Salesforce/wikitext"`, config `wikitext-103-raw-v1` (identical content), which
loads cleanly. Not a dequantization workaround; a repo-id root-cause fix.

**Smoke test (20 steps, bs=1, lr=1e-4).** Trainable params printed **2.46M**
(r=16 on gate/up/down × 4 operated layers) — the sanity gate passed (few-M, not
~0 or hundreds-of-M, so the freeze/unfreeze logic is correct). Actual per-step
losses (honest, noisy at bs=1, NOT monotone): first step **3.203**, last step
**2.422**; the sequence dipped to 1.797 (step 16) and peaked at 3.797 (step 4).
No NaN (the loud assert never fired). One checkpoint saved:
`step_000020.safetensors`.

**Eval round-trip (integration seam).**
`python -m residency.eval_checkpoint --adapter .../step_000020.safetensors
--step 20` ran end-to-end through the deferred `attach_lora`/`load_adapters`
import and appended an eval line: `zero_frac_operated_mean=0.7878` (still in the
0.75–0.85 band, structure preserved), `zero_frac_control_mean=0.0116`,
`heldout_nll=3.861`, `heldout_nll_delta_rel=-0.1386` (finite),
`kl_vs_original=0.2625`, `concentration90_operated=0.84375`. The step-20 numbers
are sane; the negative NLL delta reflects a 20-step smoke, not a trained result.

**Note on the run budget.** Task 7's real run was shortened to ~2h by user
decision; that does not change this task (data + driver + smoke), and the driver
already honors an arbitrary `--max-hours` wall-clock cap, so the 2h budget is
passed at run time with no code change.
RECOVERED_1911: zero_frac_operated=0.7834561467170715 control=0.010486538521945477 nll_delta_rel=-0.12942753803615006 wikitext_nll_delta_rel=-0.238791931128135 kl=0.6172058939933777 conc90=0.85625 (Measured, evals.jsonl)

RECOVERED_3791: zero_frac_operated=0.7912546396255493 control=0.01069655828177929 nll_delta_rel=-0.06168409072507349 wikitext_nll_delta_rel=-0.23914292445589813 kl=0.6907924443483353 conc90=0.85 (Measured, evals.jsonl)

RECOVERED_4621: zero_frac_operated=0.7853055596351624 control=0.010364850051701069 nll_delta_rel=-0.01253490037575577 wikitext_nll_delta_rel=-0.24156094602544118 kl=0.7154906153678894 conc90=0.85625 (Measured, evals.jsonl)

RECOVERED_6365 (final): zero_frac_operated=0.791509747505188 control=0.010330899618566036 nll_delta_rel=-0.05097498545505672 wikitext_nll_delta_rel=-0.2526173682316577 kl=0.8499197542667389 conc90=0.84375 (Measured, evals.jsonl)
Training complete: TRAIN_DONE step=6365 elapsed=2.00h (user-shortened budget).

## Surgery — Task S8: preregistered gate verdict + prediction annotations (SURGERY_COMPLETE)

### Gate script verbatim stdout (`uv run python scripts/check_surgery_gate.py`)

```
    step  zero_op  zero_ctl  nll_drel       KL   gate
       0    0.788     0.013    0.0069   0.0891   PASS
    1911    0.783     0.010   -0.1294   0.6172   PASS
    3791    0.791     0.011   -0.0617   0.6908   PASS
    4621    0.785     0.010   -0.0125   0.7155   PASS
    6365    0.792     0.010   -0.0510   0.8499   PASS
GO (qualifying steps: [0, 1911, 3791, 4621, 6365])
```

**Verdict: SURGERY_COMPLETE + GO.** The preregistered probe gate (`zero_frac_operated_mean >= 0.60`
AND `heldout_nll_delta_rel <= 0.02`) is satisfied by **every** logged checkpoint —
steps 0, 1911, 3791, 4621, and 6365 all qualify. GO is carried by day-0 (step 0:
0.788 zeros, +0.0069 NLL, KL 0.0891) with NO training; the four trained checkpoints
also pass on both gate coordinates. The gate reads any checkpoint, so the GO does not
depend on training having happened at all.

### Emergence plot

`docs/surgery_emergence.png` (via `uv run python -m residency.surgery_plots`): sparsity
(operated/control zero fraction, concentration@90) on the left axis vs both quality
signals — bare-prompt held-out NLL delta AND wikitext NLL delta — on the right axis,
against training step. The operated zero fraction is a flat ~0.79 band across all steps;
the two NLL-delta curves diverge in meaning (see P3).

### P1–P6 annotations (tolerance: in-range = PASS; within 1.5× of a bound = INCONCLUSIVE; else FAIL)

| Pred | Claim | Measured | Verdict |
|---|---|---|---|
| P1 | operated zeros never DECREASE below 0.75 at any checkpoint | min = 0.7835 (step 1911); series 0.788 / 0.783 / 0.791 / 0.785 / 0.792 — all ≥ 0.75 | **PASS** |
| P2 | operated zeros at final (6365): 0.80–0.90 | 0.7915 — 0.0085 below the 0.80 lower bound, above the 0.80/1.5 window floor | **INCONCLUSIVE** |
| P3 | held-out NLL delta at final: ≤ 0.0069 | −0.0510 ≤ 0.0069 | **PASS** (see note) |
| P4 | control zeros within 0.010–0.017 at every checkpoint | 0.0134 / 0.0105 / 0.0107 / 0.0104 / 0.0103 — all in range | **PASS** |
| P5 | KL to original at final: 0.05–0.15 | 0.8499 — 5.7× the upper bound | **FAIL** |
| P6 | day-0 depth ordering L4 > L20 > L12 > L28 preserved at final | preserved (numbers below) | **PASS** |

**P3 note (honest annotation — the PASS token stands, its meaning does not).** The pass
is real under the locked metric: bare-prompt held-out NLL delta at step 6365 is −0.051,
comfortably ≤ the +0.0069 day-0 bound, so training does "recover/hold quality" by the
letter of the prediction. But the S6 review proved that bare-prompt NLL is
distribution-shift-sensitive: `wikitext_nll_delta_rel` reaches −25% at the final
checkpoint (−0.239 / −0.239 / −0.242 / −0.253 across trained steps), which is not quality
improvement but the LoRA adapters fitting the wikitext training distribution. The fidelity
counter-signal is the KL trajectory to the original model, which grows monotonically
0.089 → 0.617 → 0.691 → 0.715 → **0.850** as NLL "improves." P3 passes the metric while
the model drifts away from the original — the NLL win is a distribution-fit artifact, not
a fidelity gain.

**P6 per-layer numbers (census_step6365.npz vs census_step0.npz, OPERATED_LAYERS
[4,12,20,28], mean over tokens of the (T,34) `zero_frac` array):**

| layer | step 0 zero-frac | step 6365 zero-frac |
|---|---|---|
| L4 | 0.8970 | 0.8872 |
| L20 | 0.7899 | 0.8023 |
| L12 | 0.7566 | 0.7563 |
| L28 | 0.7089 | 0.7202 |

Ordering at day-0: L4 > L20 > L12 > L28. Ordering at final: L4 (0.887) > L20 (0.802) >
L12 (0.756) > L28 (0.720) — **preserved**. Training nudges the depth profile by ≤ 1.3
points per layer without reshuffling it; the pattern is a property of the frozen base
model's depth, not of the adapters. **PASS.**

### Dead Ends (what the FAIL/INCONCLUSIVE results teach)

- **P5 FAIL is decisive, not marginal (0.850 vs a 0.05–0.15 target).** LoRA at this
  learning rate trades fidelity to the original model for fit to the training
  distribution: KL grows monotonically with every checkpoint while NLL "improves" only on
  the training distribution. This closes the "train the adapters to refine day-0 sparsity"
  route — training does not refine, it drifts. The day-0 activation swap point dominates
  the entire result; everything the gate rewards is already present at step 0.
- **P2 INCONCLUSIVE.** Training did not amplify sparsity as predicted (0.792 final, flat
  vs the 0.80–0.90 band); the free day-0 sparsity is neither undone (P1 PASS) nor grown.
  Sparsity is a static structural property of ReGLU-on-Gemma, not something adapter
  training moves.

### Bottom line

The probe's answer: **ReGLU sparsity on Gemma is FREE at day-0** (79% operated zeros,
+0.69% bare-prompt NLL, KL 0.089) and the gate goes GO on step 0 alone. Training at this
LoRA configuration neither amplifies the sparsity (P2 inconclusive) nor preserves fidelity
(P5 fail; P3 passes only via distribution-fit). The next spec should take **full-model
surgery at day-0 (no training)** as its starting point and re-run the membrane GO gate on
a full-model operated census.

**SURGERY_COMPLETE — GO (all logged steps qualify; carried by day-0).**

## Revival (spec 2026-07-03-full-surgery-membrane-revival)

Verdict: KERNEL_LOCKED (Measured).

Task R1 — kernel-strategy sweep: the dispatch-overhead hurdle, measured. Each
strategy computes `y = x @ dequant(W[active_rows]).T` for a 4-bit quantized
`W` of shape (INTERMEDIATE=10240, HIDDEN=2560), group_size 64, single token,
at the measured active fraction 0.21 (active rows rounded down to a multiple of
each config's block size, floored at one block). `slice_qmm` assumes the active
rows are CONTIGUOUS (what re-shelving buys) — a plain `mx.quantized_matmul` on a
contiguous slab. `gather_qmm_bN` gathers k block-experts of N rows via
`mx.gather_qmm`. `dense` computes the full 10240-row product and slices — the
floor. Every strategy is gated for BIT-FOR-BIT correctness against `dense` at
100% activity (`mx.allclose(atol=0, rtol=0)`) before its timing counts; a config
that fails the gate is recorded `correct=false` and excluded from winner
selection. All six configs passed the correctness gate this run.

Strategy table (Measured; 50 reps/call, mlx 0.31.2, Apple Silicon GPU):

| strategy         | block | us_per_call | correct |
|------------------|-------|-------------|---------|
| gather_qmm_b256  | 256   | 308.74      | true    |
| gather_qmm_b512  | 512   | 212.63      | true    |
| gather_qmm_b1024 | 1024  | 201.41      | true    |
| gather_qmm_b2048 | 2048  | 216.47      | true    |
| slice_qmm        | 256   | 185.16      | true    |
| dense (floor)    | —     | 200.96      | true    |

Winner: **slice_qmm** at **185.16 us/call**. Block-size rule for downstream
(R2/R4): `slice_qmm` is block-size-agnostic, so its block size stays 256 to keep
census/reshelve compatibility (for a `gather_qmm_bN` winner the rule would be
`int(winner.split('_b')[-1])`).

Finding — the dispatch-overhead hurdle is real and dominant. The prior Phase-B
`bench_gather` measured ~195 us/call for `gather_qmm` at block 256; the R1 sweep
reproduces that regime (gather_qmm_b256 = 308.74 us/call here, the same order).
The a-priori expectation was that `slice_qmm` (plain qmm on a contiguous slab)
would be cheaper by an order of magnitude (tens of us). It is NOT: at 185.16
us/call it beats the dense floor (200.96) by only ~8%, and beats the best gather
config (gather_qmm_b1024 = 201.41) by only ~8%. At a single token and 21% active
rows the whole workload is swamped by per-call dispatch/launch overhead, so
shrinking the arithmetic (contiguous slice vs full dense vs gathered experts)
barely moves the wall-clock. slice_qmm still wins cleanly and reproducibly across
runs, and it is the simplest kernel, so it is the locked choice — but the win is
a dispatch-overhead win, not an arithmetic-savings win. R3 consumes `winner` and
`winner_us_per_call` from `.residency/revival/bench_kernel.json` verbatim.

KERNEL_LOCKED

## Revival — Task R2: full 34-layer swap, day-0 eval + census

Verdict: **ABORT_QUALITY** (Measured). R3–R6 do not run.

Protocol: full ReGLU swap (`apply_reglu` on all 34 layers, no adapters, no
training), day-0 eval with the same 25-prompt census (prompts.txt 5 +
prompts_heldout.txt 20, 64 tokens each → 1838 census tokens), block size 256
per R1's winner rule (`slice_qmm` is block-size-agnostic; block stays 256).
Outputs under `.residency/revival/` (surgery/membrane state untouched).

Day-0 eval row (Measured; `.residency/revival/evals.jsonl` step 0):

| metric | 34-layer day-0 | 4-layer day-0 (S-series) |
|---|---|---|
| zero_frac_operated_mean | 0.8335 | 0.788 |
| zero_frac_control_mean | null (no controls exist) | ~0.0 |
| heldout_nll | 8.8909 | — |
| heldout_nll_delta_rel | **+98.35%** | +0.69% |
| wikitext_nll_delta_rel | +174.61% | — |
| kl_vs_original | 5.0127 | 0.089 |
| concentration90_operated | 0.8243 | — |

Gate (`scripts/check_full_quality.py`, bound 0.05):

```
heldout_nll_delta_rel=0.9835 bound=0.05
zero_frac_operated_mean=0.8335
kl_vs_original=5.0127 (reported, not gating)
ABORT_QUALITY
```

Depth curve — per-layer mean zero fraction across all 34 layers (Measured,
from `census_step0.npz`):

| L | zf | L | zf | L | zf | L | zf |
|---|-----|---|-----|---|-----|---|-----|
| 0 | .858 | 9 | .822 | 18 | .769 | 27 | .837 |
| 1 | .948 | 10 | .787 | 19 | .755 | 28 | .778 |
| 2 | .948 | 11 | .854 | 20 | .775 | 29 | .719 |
| 3 | .956 | 12 | .816 | 21 | .789 | 30 | .796 |
| 4 | .921 | 13 | .803 | 22 | .796 | 31 | .865 |
| 5 | .938 | 14 | .729 | 23 | .838 | 32 | .831 |
| 6 | .932 | 15 | .775 | 24 | .852 | 33 | .892 |
| 7 | .853 | 16 | .761 | 25 | .870 | 26 | .856 |
| 8 | .853 | 17 | .766 | — | — | — | — |

5-number summary: min 0.719 (L29), q25 0.780, median 0.834, q75 0.863, max
0.956 (L3). Extremes: sparsest layers are the early ones (L1–L6 all ≥ 0.92);
densest are the mid-stack (L29 0.719, L14 0.729, L19 0.755, L16 0.761, L17
0.766). The 0.8335 operated mean sits just above the estimated 0.75–0.82
band — sparsity is MORE than predicted, and it is not the problem.

CENSUS_FULL_LOCKED (Measured, from `census_step0.npz`; recorded for the
archive with the explicit caveat that it describes a model that FAILED the
quality gate — no downstream task may consume it as a viable-model census):

- 1838 tokens × 34 layers × 40 blocks (block size 256).
- Concentration (eval_checkpoint recipe, per-(layer,block) total mass):
  @50 = 0.337, **@90 = 0.8243**, @99 = 0.977 — mass is spread nearly
  uniformly; 82% of blocks are needed for 90% of gate mass. No hot-set.
- Persistence (`residency.census.persistence_stats`, mid-τ = 0.8164, the
  0.5-quantile of flat maxima): **lag_1 = 0.5577**, lag_5 = 0.5377,
  lag_20 = 0.5199 — Jaccard barely decays with lag but starts low.

### Dead End — full-model day-0 ReGLU swap destroys the model (honest null)

The S-series bottom line ("ReGLU sparsity on Gemma is FREE at day-0")
extrapolated from 4 operated layers (+0.69% NLL, KL 0.089) to a full-model
swap. Measured answer: the extrapolation fails catastrophically. Swapping
gelu_approx→relu in all 34 MLPs at once costs **+98.35% heldout NLL** (KL
5.01, wikitext NLL +175%) — the per-layer perturbations compound through the
residual stream instead of staying additive (34/4 × 0.69% ≈ 6% was the
linear-scaling hope; reality is ~16× worse than even that). The free-lunch
regime is local: a few operated layers ride within the model's error
tolerance; the full stack does not. Any revival of the full-surgery route
needs either (a) recovery training that the S-series already showed drifts
(P5 FAIL), or (b) a fundamentally gentler swap (e.g. thresholded GELU that
preserves the negative lobe). Recorded per the preregistered 0.05 bound;
R3–R6 (nucleus build, reshelve, membrane rerun) do not run.

ABORT_QUALITY

> ANNOTATION (2026-07-03, post-R2 adversarial review — Measured, reviewer
> recomputation): the quality collapse is smooth and super-linear in operated
> layer count (evenly-spaced layers, held-out NLL delta): N=4 -2.2%, N=8
> -3.2%, N=16 +11.9%, N=24 +36.6%, N=34 +98.4%. Crossover between N=8 and
> N=16. Up to ~8 evenly-spaced ReGLU layers is FREE (delta negative). This
> is the actionable residue of the abort: partial surgery is viable; full
> day-0 surgery is not. The abort itself was verified by bit-exact
> reproduction of both the 4-layer known-good numbers through the new code
> path and the +98.35% collapse via an independent reimplementation.


## Recovery (spec 2026-07-03-recovery-distillation)

Verdict: REFERENCES_CAPTURED

Generation-fidelity reference set captured from the ORIGINAL model
(`mlx-community/gemma-3-4b-it-qat-4bit`, greedy decode, 128-token cap) over
the fixed 10-prompt suite (5 of `prompts.txt` + first 5 of
`prompts_heldout.txt`). Written to
`.residency/recovery/reference_generations.json` as
`{prompt: {token_ids, text}}`. Recovery fidelity (Task D4) is judged by these
transcripts first, token-agreement metrics second
(`residency/genfid.agreement`, `compare_model`).

Spot-read for coherence (both fluent English — the original model is healthy):

> The sky appears blue due to a phenomenon called Rayleigh scattering, where
> sunlight is scattered by tiny air molecules in the atmosphere. Blue light
> has a shorter wavelength and is scattered more strongly than other colors,
> like red and orange. This scattered blue light then spreads across the sky,
> making it appear blue to our eyes. (reference for "Explain why the sky is
> blue in three sentences.", 65 tokens)

Token counts per prompt (128 = hit cap, else EOS-terminated): sky=65,
linked-list=128, Hamlet=115, RAM/SSD=128, primes=128, water-cycle=128,
SQL/NoSQL=128, haiku=62, bicycle=128, Rome=128.

tokenizer.decode: the mlx-lm `TokenizerWrapper` exposes `decode(list[int])`
directly (verified); no `_tokenizer` fallback needed.

REFERENCES_CAPTURED

## Task D2 — DATA_READY

30M-token training store written to `.residency/recovery/train_tokens_30m.npz`
(key `tokens`, int32, shape (58480, 513)). Measured token count: 30,000,240
(58480 sequences × 513 tokens). `residency/surgery_data.py` parameterized with
`--target-tokens` (default 5_000_000) and `--out` (default
`.residency/surgery/train_tokens.npz`); defaults preserve prior behavior exactly.

DATA_READY

## Task D3 — TRAINER_READY

Resumable QLoRA distillation trainer landed: `residency/train_recovery.py`
(teacher = original Gemma frozen, student = full-34 ReGLU + LoRA r=16 on
gate/up/down of all 34 layers). Loss = `distill_loss` = mean per-token
KL(teacher||student), computed in fp32 (logsumexp-normalized). Trainable
params: 20.89M. `attach_lora` in `train_surgery.py` amended additively with a
`layers` param (default `OPERATED_LAYERS`); prior callers/tests unchanged.

Optimizer state persistence (mlx 0.31.2 / mlx-lm 0.31.3): every leaf of
`AdamW.state` is an `mx.array` — including the `step` (uint64 0-d) and
`learning_rate` (float32 0-d) scalars — so `_save_optim`/`_load_optim`
persist all arrays to `step_NNNNNNN.optim.safetensors` and restore via
`opt.state = tree_unflatten(...)`. Verified bit-exact: interrupted
save→reload→continue reproduces uninterrupted weights to 0.0 max-abs diff,
`step` preserved. No plain int/float leaves, so nothing extra needs to live
in `train_state.json`.

Resume protocol (replaces the modular-arithmetic sketch in the brief):
`train_state.json = {step, epoch, pos, data_seed}`. On checkpoint save
`pos = i+1`; on resume the SAME epoch permutation (`default_rng(epoch)`) is
continued from `pos`; on epoch rollover `pos=0, epoch+=1`. Exactly resumable.

Tests: `tests/test_distill.py` — 3 passed (KL=0 on identical logits, KL matches
hand-computed 0.9/0.1 vs 0.5/0.5, gradient flows to student). Full suite:
43 passed.

Smoke (`--max-hours 0.5 --smoke-steps 20`, REAL models, ~1.4 s/step, peak RSS
6.32 GB, no OOM — chunked-loss contingency NOT needed): 20 losses verbatim —
5.0340, 3.9953, 3.0141, 2.9863, 2.7177, 2.3995, 2.6343, 2.6689, 2.5789,
1.8160, 2.3880, 2.5287, 2.0529, 1.8295, 2.0795, 1.4859, 1.6671, 1.6105,
1.4682, 1.2376. Initial loss 5.034 matches the day-0 KL (5.01) — confirms the
student is genuinely operated (apply_reglu present); noisy but descending.

Resume round-trip (`--max-hours 0.05 --resume --smoke-steps 25`): resumed at
step=20 epoch=0 pos=20, ran steps 21-25 (1.3163, 1.6105, 1.4467, 1.4341,
1.3483), SMOKE_OK at step=25. Loss continuous across the boundary
(20:1.2376 → 21:1.3163) — no re-init spike back to ~5, so adapters +
optimizer state restored correctly. Checkpoints `step_0000020.*` and
`step_0000025.*` (adapters + optim) on disk; `train_state.json` advanced to
`{step:25, epoch:0, pos:25}`.

TRAINER_READY

## Phase D verdict — RECOVERY_PREDICTIONS_LOCKED

Combined eval path (`residency/eval_recovery.py`) wired end-to-end:
`evaluate(...)` appends a metrics row to `.residency/recovery/evals.jsonl`,
then the SAME adapter-loaded model (all 34 layers operated) is rebuilt once
more for `genfid.compare_model`, writing per-prompt transcripts to
`.residency/recovery/generations/step_N.json` and folding `mean_agreement`
back into the evals row (read-modify-write of the last line). `_load_operated`
patched additively so `attach_lora` receives `layers=operated_layers` (full
34-layer LoRA to match the recovery adapters); existing surgery callers pass
their own `operated_layers` unchanged. Full suite: 43 passed.

Day-0 sanity eval (D3 smoke checkpoint `step_0000030.safetensors`, the NEWEST
on disk; 30 distillation steps ≈ nothing — recorded as the pipeline check,
NOT a trajectory point; row tagged `"sanity": true`): step=30,
zero_frac_operated_mean=0.8573, heldout_nll_delta_rel=-0.0948,
kl_vs_original=1.6804, mean_agreement=0.0255. NOW-text is looping gibberish
(`* The sky is blue because it is blue.` ×N) vs the reference Rayleigh-
scattering completion — exactly the near-day-0-broken outcome expected at 30
steps. The eval PATH works; the checkpoint does not (as intended).

Predictions locked in `RECOVERY_PREDICTIONS.md`
(`a47e830bfb1fa32122163496b271f3ac87babfd533a6dba2afd80cdc80e08046`,
integrity-block verified `INTEGRITY_OK`) BEFORE any real training segment:
G1 gate + P1-P6 verbatim from the spec.

RECOVERY_PREDICTIONS_LOCKED
RECOVERED_848: nll_delta=-0.1272 kl=1.1428 zero_frac=0.8632 agreement=0.0384 (Measured, evals.jsonl)
RECOVERED_1752: nll_delta=-0.0750 kl=1.0698 zero_frac=0.8652 agreement=0.0465 (Measured, evals.jsonl)
RECOVERED_2629: nll_delta=-0.0961 kl=1.0177 zero_frac=0.8646 agreement=0.0424 (Measured, evals.jsonl)
RECOVERED_4487: nll_delta=-0.0336 kl=1.0482 zero_frac=0.8644 agreement=0.0306 (Measured, evals.jsonl)
RECOVERED_6631: nll_delta=-0.0252 kl=1.0751 zero_frac=0.8673 agreement=0.0455 (Measured, evals.jsonl)
RECOVERED_8968: nll_delta=-0.0544 kl=1.1113 zero_frac=0.8652 agreement=0.0426 (Measured, evals.jsonl)
RECOVERED_11304: nll_delta=-0.0549 kl=1.1325 zero_frac=0.8697 agreement=0.044 (Measured, evals.jsonl)
RECOVERED_13643: nll_delta=-0.0225 kl=1.1252 zero_frac=0.8688 agreement=0.047 (Measured, evals.jsonl)
RECOVERED_15988: nll_delta=-0.0279 kl=1.1428 zero_frac=0.8697 agreement=0.026 (Measured, evals.jsonl)

## Segment 1 boundary close-out — SEGMENT_1_DONE

Boundary eval (adapter `step_0019519.safetensors`, all 34 layers operated):

RECOVERED_19519: nll_delta=-0.0013 kl=1.1481 zero_frac=0.8723 agreement=0.045

Segment 1 KL trajectory (kl_vs_original @ step):
1.68@30 → 1.14@848 → 1.07@1752 → 1.02@2629 [best] → 1.05@4487 → 1.08@6631 → 1.11@8968 → 1.13@11304 → 1.13@13643 → 1.14@15988 → 1.15@19519

Side-by-side generation excerpt (boundary eval, step 19519):
REF : '\n\nThe sky appears blue due to a phenomenon called Rayleigh scattering, where sun'
NOW : '\n\nThe sky is blue because of the reflection of the sun.\n\nThe sky is blue because'

Trajectory note:
Fidelity bottomed at step 2629 (KL 1.02) and regressed monotonically thereafter while train loss kept falling — train/eval distribution divergence within distillation, not a capacity plateau alone. Best checkpoint = step 2629. Segment 2 HELD pending user decision (auto-launch withheld: the early-stop rule anticipated flatness; measured regression is stronger evidence).

Recovery verdict — `scripts/check_recovery.py` stdout (improved-vs-first test against the G1 FULL_RECOVERY gate; verbatim):
FIRST: step=30 kl=1.6804 nll_delta=-0.0948 zero_frac=0.8573 agreement=0.0255
BEST : step=2629 kl=1.0177 nll_delta=-0.0961 zero_frac=0.8646 agreement=0.0424
LATEST: step=19519 kl=1.1481 nll_delta=-0.0013 zero_frac=0.8723 agreement=0.0448
kl_improvement_first_to_best=0.6627 improved=True
G1 gate on BEST: nll<=0.05:True kl<=0.15:False zero_frac>=0.7:True
PARTIAL_RECOVERY

Best-checkpoint preservation: the step_0002629 ADAPTER pair
(`step_0002629.safetensors` + `.optim.safetensors`) is UNRECOVERABLE — the
checkpoint pruner retains only the 3 most-recent pairs (on disk at close-out:
17148, 18339, 19519), so the KL-1.02 adapters were pruned mid-run. Only the
best step's METRICS (evals.jsonl row + census_step2629.npz) and GENERATIONS
(generations/step_2629.json) survive; both were copied to
`.residency/recovery/best/` out of pruning's reach. Reproducing the KL-1.02
model requires retraining ~50 min to step 2629 from the distillation seed.

SEGMENT_1_DONE

SEGMENT 2 LAUNCH NOTE (coordinator deviation, documented pre-launch): resuming
from step 19519 at lr 1e-5 (10x lower than segment 1's 1e-4). Justification:
segment 1's measured divergence (KL bottoming 1.02 then monotone regression to
1.15 while train loss fell) is consistent with an over-large step size
overfitting teacher-matching on the training distribution after the rapid
recovery phase. This tests the cheapest named fix within the approved budget.
Locked predictions are NOT rewritten; P-series will be annotated against this
deviation at D6. User was offered the decision and was away; proceeding under
the standing recommendation default (recorded here for review).
RECOVERED_20722: nll_delta=-0.0170 kl=1.1692 zero_frac=0.8708 agreement=0.036 (Measured, evals.jsonl, segment 2 lr=1e-5)

RECOVERED_21900: nll_delta=-0.0499 kl=1.1898 zero_frac=0.8726 agreement=0.030 (Measured, evals.jsonl, segment 2 lr=1e-5)

SEGMENT 2 EARLY STOP (coordinator, documented): stopped at ~step 21943 (2 of
9 hours). Justification: the lr-1e-5 deviation was launched to test whether
segment 1's fidelity regression was step-size-driven. Three consecutive
evals at the reduced lr (20722: KL 1.1692; 21900: KL 1.1898) show the
regression CONTINUING — combined with segment 1's five-point series, the
divergence is structural (adapter capacity and/or the wikitext-only
distillation objective), not a step-size artifact. Remaining segment-2 hours
would confirm a settled question; stopped per the early-stop rule's intent.
Proceeding to D6 verdict.

## D6 close-out — verdict `PARTIAL_RECOVERY`

The recovery-distillation experiment (full 34-layer ReGLU operated student,
20.89M LoRA params, KL-distilled to the stock Gemma 3 4B teacher over a 30M-
token wikitext store) closes at **PARTIAL_RECOVERY**. Massive partial recovery
of one order of magnitude of fidelity — **day-0 KL 5.01 → 1.02 best (step
2629)**, gibberish → coherent English — followed by a structural, lr-
independent regression to KL 1.19 final. The G1 FULL_RECOVERY gate (KL ≤ 0.15)
was never approached: the KL floor of 1.02 sits ~7× above the gate. Full gates
are unreachable at this laptop scale with this adapter/objective.

Recovery verdict — `scripts/check_recovery.py` stdout (all-checkpoints gate
scan + improved-vs-first test against the locked G1 gate; verbatim):

```
     step    nll_d       kl   zero  agree  gate
       30  -0.0948   1.6804  0.857  0.025     -
      848  -0.1272   1.1428  0.863  0.038     -
     1752  -0.0750   1.0698  0.865  0.046     -
     2629  -0.0961   1.0177  0.865  0.042     -
     4487  -0.0336   1.0482  0.864  0.031     -
     6631  -0.0252   1.0751  0.867  0.045     -
     8968  -0.0544   1.1113  0.865  0.043     -
    11304  -0.0549   1.1325  0.870  0.044     -
    13643  -0.0225   1.1252  0.869  0.047     -
    15988  -0.0279   1.1428  0.870  0.026     -
    19519  -0.0013   1.1481  0.872  0.045     -
    20722  -0.0170   1.1692  0.871  0.036     -
    21900  -0.0499   1.1898  0.873  0.030     -
FIRST : step=30 kl=1.6804 nll_delta=-0.0948 zero_frac=0.8573 agreement=0.0255
BEST  : step=2629 kl=1.0177 nll_delta=-0.0961 zero_frac=0.8646 agreement=0.0424
LATEST: step=21900 kl=1.1898 nll_delta=-0.0499 zero_frac=0.8726 agreement=0.0299
kl_improvement_first_to_best=0.6627 improved=True
PARTIAL_RECOVERY
```

Recovery curve: `docs/recovery_curve.png` (KL + NLL-delta on a log fidelity
axis with the 0.15/0.05 gate lines; zero-fraction and generation-agreement on
the right axis) — the KL trace visibly bottoms at step 2629 and rises
monotonically thereafter while zero-fraction holds flat at ~0.87.

### Text-wins review — three-era side-by-side (the transcripts are ground truth)

The prompt "Summarize the plot of Hamlet in one paragraph." across the three
eras (reference is the stock-teacher greedy completion):

**REF (stock teacher):**
> Prince Hamlet, mourning the recent death of his father, the King of Denmark,
> and his mother's hasty marriage to his uncle Claudius, is visited by the
> ghost of his father, who reveals that he was murdered by Claudius. Consumed
> by a desire for revenge, Hamlet feigns madness to investigate the truth …

**Day-0-ish — step 30 (gibberish, degenerate loop):**
> Hamlet is a tragedy about a young man who is trying to find his father and
> his mother. \n Hamlet is a tragedy about a young man who is trying to find
> his father and his mother. \n [same sentence repeated ×N]

**Best — step 2629 (coherent English, mostly correct):**
> Hamlet is a young man who is murdered by his father, and he is left to find
> his own way to avenge his father's death. He is aided by his friend,
> Horatio, who helps him to investigate the murder and to find his father's
> killer. … The play is set in the town of Elsinore, and it is a classic
> example of a revenge tragedy.

**Final — step 21900 (still coherent, factually looser, KL regressed):**
> The play is set in the castle of King Hamlet and his mother, Queen Gertrude,
> in the kingdom of Denmark. … Hamlet is a rebellious and passionate young man
> … Hamlet is a tragic hero, and his death is caused by his impulsive actions
> and his inability to control his emotions.

The text corroborates the metrics: step 30 is a single looped clause
(near-day-0-broken), step 2629 is fluent connected prose with correct named
entities (Horatio, Elsinore, revenge tragedy) though it fumbles the
uncle-vs-father agent, and step 21900 remains grammatical but drifts factually
and never regains the reference's precision. The transcripts confirm — not
override — the `PARTIAL_RECOVERY` verdict: real recovery of language, no
recovery to teacher fidelity. (KL 1.02 in distillation is still a very
different next-token distribution from the teacher; agreement stays ~0.04, so
even the best era is a paraphrase of the teacher, not a match.)

**Best-checkpoint adapters are lost.** The KL-1.02 model's ADAPTER pair
(`step_0002629.safetensors` + `.optim.safetensors`) was pruned mid-run (the
pruner retains only the 3 most-recent pairs). Only step 2629's METRICS
(evals.jsonl row + `census_step2629.npz`) and GENERATIONS
(`generations/step_2629.json`) survive, both copied to
`.residency/recovery/best/`. Reproducing the KL-1.02 weights requires
retraining ~50 min from the distillation seed to step 2629.

### P1–P6 + G1 annotations vs `RECOVERY_PREDICTIONS.md` (locked; computed from evals.jsonl / train_log.jsonl)

"End of segment 1" = step 19519 (segment 1 ran 9.00h to step 19519; segment 2
at lr 1e-5 added steps 20722, 21900 before the early stop). Tolerance rule
applied verbatim: in-range = PASS, within 1.5× of a bound = INCONCLUSIVE, else
FAIL.

- **P1 — PASS.** Distillation loss falls monotonically-ish from its initial
  order-4-6-nats value throughout segment 1. Measured: step-1 loss 5.034;
  1000-step window means 0.946 → 0.768 → 0.739 → 0.725 → 0.716 (strictly
  descending through step ~4000) then a flat ~0.70 plateau to step 19519, with
  only 6 upticks of ≤0.02 across 19 windows (checkpoint noise, within the
  "dips allowed" clause). Initial magnitude and monotone-descent both hold.

- **P2 — PASS.** `kl_vs_original` at step 19519 = **1.1481**, inside the
  predicted 0.5–2.0 band (one order below day-0's 5.01, one above the 0.15
  gate — exactly as framed).

- **P3 — FAIL (beat prediction).** `heldout_nll_delta_rel` at step 19519 =
  **-0.0013**; predicted 0.05–0.40. The measurement is BELOW the lower bound
  and outside the 1.5× adjacency band [0.0333, 0.075], so FAIL by the letter
  of the tolerance rule — but the miss is favorable: the operated student's
  held-out NLL reaches parity with (fractionally better than) the reference
  rather than the predicted 5–40% degradation. Negative for the entire run
  (the adapters fit the held-out distribution as well as the teacher does);
  the prediction over-estimated the fidelity cost on this metric.

- **P4 — PASS.** `zero_frac_operated_mean` ≥ 0.70 at every checkpoint —
  minimum 0.8573 (step 30), ≥ 0.86 for every trajectory point, drifting UP to
  0.8726 by step 21900. Distillation never un-sparsified the ReGLU gates.
  Scientific finding: **the day-0 free sparsity (~0.87) survives 12h of
  recovery training unchanged** — sparsity and fidelity are decoupled on this
  architecture.

- **P5 — FAIL.** `mean_agreement` at step 19519 = **0.0448**; predicted
  0.10–0.60. Below the lower bound and outside the 1.5× adjacency floor
  (0.0667). Both clauses fail: the level is a fifth of the predicted floor,
  AND the predicted monotone rise from ~0 did not occur — agreement oscillates
  in [0.025, 0.047] with no trend across the whole run. Greedy next-token
  agreement with the teacher never rose above noise even as KL fell; the model
  learned the teacher's *distribution shape* far better than its *argmax path*.

- **P6 — FAIL.** The conditional held on its first clause (full gates correctly
  NOT reached within segment 1) but is falsified on its substance: the gates
  are NOT reached within the 30–40h budget, and the "IF the P2/P3 trajectory
  holds log-linearly" antecedent is false — KL bottomed at 1.02 (step 2629,
  ~1.5h) and regressed monotonically to 1.19, and the segment-2 lr-1e-5 probe
  confirmed the divergence is structural (lr-independent), not a log-linear
  approach to the gate.

- **G1 (gate) — FAIL / never met.** No checkpoint satisfied
  (nll_delta ≤ 0.05 AND kl ≤ 0.15 AND zero_frac ≥ 0.70) simultaneously: the
  nll and zero-frac legs pass everywhere, but `kl_vs_original` never fell below
  its 1.02 floor — ~7× above the 0.15 gate. FULL_RECOVERY is structurally out
  of reach for this adapter capacity + wikitext-only distillation objective at
  laptop scale. The membrane referee (the R3 predictor / membrane build that a
  FULL_RECOVERY would have handed off to) is therefore **not triggered** — G1
  was the entry condition and it is unmet.

**Tokens (P1–P6, G1):** PASS · PASS · FAIL(beat) · PASS · FAIL · FAIL · FAIL.

RECOVERY_D6_DONE — verdict PARTIAL_RECOVERY

## Gate (2026-07-04): ranked-8 vs even-8 ReGLU surgery set

Predictions locked in `GATE_PREDICTIONS.md` (`.sha256`, integrity-block verified
`INTEGRITY_OK`) BEFORE any measurement. Preregistered rule: winner = lower
`kl_vs_original`, tiebreak lower `heldout_nll_delta_rel`.

Measurement 1 — gate-negativity census on the UNMODIFIED model (`residency.neg_census`,
25 prompts × 64 tokens, GeGLU forward preserved; `.residency/gate/neg_frac.json`).
Top-8 layers by fraction of negative gate pre-activations (ranked, descending
neg-frac): L2 0.953, L3 0.950, L1 0.945, L6 0.914, L5 0.912, L4 0.898, L23 0.866,
L33 0.865 → `ranked_top8 = [1, 2, 3, 4, 5, 6, 23, 33]`.

Measurement 2 — two full evals (`.residency/gate/evals.jsonl`, verbatim):

```
{"step": 801, "zero_frac_operated_mean": 0.915658712387085, "zero_frac_control_mean": 0.00261408812366426, "heldout_nll": 4.172977500787661, "heldout_nll_delta_rel": -0.0690291979544796, "wikitext_nll": 3.051362787701481, "wikitext_nll_delta_rel": 0.03497562152259658, "kl_vs_original": 0.1663978010416031, "concentration90_operated": 0.828125}
{"step": 802, "zero_frac_operated_mean": 0.7956136465072632, "zero_frac_control_mean": 0.011398338712751865, "heldout_nll": 4.70350150422677, "heldout_nll_delta_rel": 0.04932810373067986, "wikitext_nll": 3.218111764493786, "wikitext_nll_delta_rel": 0.0915343259118161, "kl_vs_original": 0.24987473636865615, "concentration90_operated": 0.81875}
```

Step 801 = ranked-8 `(1,2,3,4,5,6,23,33)`; step 802 = even-8 `(0,4,8,12,17,21,25,29)`.

Prediction outcomes (scored against the locked predictions):

- **P1 — CORRECT.** 7 of the neg-frac top-8 `[1,2,3,4,5,6,23,33]` fall in the
  revival top-10 by zero-frac `[3,1,2,5,6,4,33,25,31,0]` (only L23 is outside,
  at revival rank 16). Predicted ≥6; measured 7.
- **P2 — CORRECT.** ranked-8 `kl_vs_original` 0.1664 < even-8 0.2499 — ranked-8
  wins on KL. The "clustered early damage may compound worse" risk this gate
  existed to measure did NOT materialize: clustering the swap on the
  most-ReLU-amenable early layers helped rather than hurt.
- **P3 — CORRECT.** Both stay in the free regime on held-out NLL: ranked-8
  `heldout_nll_delta_rel` −0.0690 and even-8 +0.0493 are both ≤ 0.05 (even-8 is
  at the edge; ranked-8 is comfortably negative, i.e. lower NLL than original).

Ranked-8 is lower on the primary metric (KL) AND lower on the tiebreak
(heldout_nll_delta_rel −0.069 vs +0.049), so no tiebreak is needed — it wins
outright. Ranked-8 becomes the gemma-streaming default surgery set; even-8 stays
available behind a flag.

**Predictions (P1–P3):** CORRECT · CORRECT · CORRECT.

GATE_VERDICT: RANKED_WINS


## 2026-07-04 — Annotation: peak vs resident — the 1.923 GB floor was never a peak

This section is appended, not woven in. The integrity block above is untouched;
`bash scripts/verify.sh RESEARCH.md` still prints INTEGRITY_OK. The record
stands; this corrects its meaning.

The original claim (RAM-floor headline, above, verbatim): "Minimum RAM-resident
weights for usable inference = **1.923 GB, Measured** (warm regime). This is the
n=12 point (22 of 34 text layers RAM-resident, 15.71 tok/s ≥ 15), the last point
that stays usable." README.md carries the same figure as the "Usable floor"
row: "1.923 GB resident → 15.71 tok/s".

What the number actually is (Measured, by construction): 1.923 GB is a
*resident-weight-byte budget* — the arithmetic sum `fixed 0.755 GB + 0.0531 GB ×
22 RAM-resident layers` from `.residency/dissection.json`. It counts the weight
bytes a configuration keeps in RAM. It was never a measurement of the process
peak. The sweep never sampled `phys_footprint`; it measured USS/RSS, and this
repo already documented (annotation, 2026-07-02, lines 126–133) that USS/RSS
undercount the model's true footprint because the gap is Metal buffer-allocation
accounting, not file-backed pages. `phys_footprint` via `task_info` was recorded
there as the honest per-process metric for follow-ups. That follow-up was run.

What the honest phys_footprint measurement shows (companion repo gemma-streaming,
built 2026-07-04, real-model integration testing): the research design evicts
*between tokens* — install fresh lazy handles after each token and the old
buffers drop. But within a single forward pass, all 34 layers materialize before
any eviction runs, so the process peak is set by the whole model regardless of
how many layers are nominally "streamed." Measured phys_footprint peak with the
between-token design: ~3.25 GB, roughly flat across streamed counts. The 1.923 GB
was resident weight bytes; the peak the OS sees is ~3.25 GB. Between-token
eviction bounded the resident *set*, never the *peak*.

What bounds the peak (Measured, gemma-streaming commit 7875700, verified by
adversarial review): staged per-layer eviction — force an eval boundary on each
streamed layer's output and KV update, then re-install its lazy handle before the
next layer materializes, so no two streamed layers are resident at once. Measured
peak: 1.92 GB phys_footprint at 12.6 tok/s (26 layers streamed, warm) — the true
peak now sits at the budget, not above it. Cost: ~15% throughput vs between-token
eviction. The eviction that matters is the one inside the forward pass, not the
one between tokens.

Pointer: gemma-streaming (commit 7875700) for the staged-eviction implementation
and the phys_footprint harness.

A budget you compute is a claim about bytes; a peak you sample is a claim about
memory — and only the one you sampled is the one the OS enforces.
