# Gemma Memory Residency: Design

**Date:** 2026-07-02
**Status:** Approved (user confirmed model, benchmark contract, and phasing)
**Location:** `memory/` (this repo)

## Goal

Take Gemma 3 4B apart and learn, empirically, how much of the model can be pushed
out of unified memory (RAM) into storage (SSD) before inference stops being usable,
measured layer by layer against a stock baseline. Educational and experimental:
the deliverable is knowledge (a curve, a floor, a RESEARCH.md of predictions vs
measurements), not a production engine.

## Core question

Every decode token must touch every weight once, so decode throughput is bounded by
(bytes readable per second at the weights' residence) / (bytes per token).
RAM on an M3 Max moves hundreds of GB/s; the SSD moves single-digit GB/s. The
experiment quantifies exactly where between those two ceilings a mixed-residency
model lands, and how far resident-set size can be de-escalated before crossing our
usability thresholds.

## Model

**Gemma 3 4B** (mlx-community quantized checkpoint, 4-bit; ~2.6 GB weights, 34
transformer layers). Chosen because it is large enough that per-layer residency
choices visibly move the numbers, small enough to iterate quickly, and well
supported in MLX.

## Two builds, one benchmark suite

1. **Baseline ("ideal current version"):** stock Gemma 3 4B via standard `mlx-lm`,
   all weights resident in unified memory. Benchmarked first; its numbers are the
   reference row in every comparison.
2. **Ours (dissected version):** a Python MLX inference loop written here, where
   every layer's weights have an assigned residence: RAM or SSD. SSD-assigned
   layers are loaded just-in-time each forward pass and evicted after. The RAM/SSD
   split is swept: 34/0 layers resident, 30/4, 24/10, … down to near-zero.

## Benchmark contract

The same harness runs both builds. Fixed inputs: a fixed prompt set and fixed
generation length per run. Per-run metrics:

- decode tok/s and prefill tok/s (reported separately)
- time-to-first-token
- resident memory over time (sampled during the run; peak and steady-state)
- disk-read / page-fault activity during decode

Output: one comparison table plus plots, with RAM budget on the x-axis, throughput and
resident memory on the y-axis.

**Thresholds (set before measuring):**
- *Usable:* ≥ 15 tok/s decode
- *Memory target:* ≤ 2 GB resident

The headline result is where the sweep curve crosses each threshold.

## Dissection

Before any streaming work, `dissect.py` opens the checkpoint and maps it:
per-tensor and per-layer byte counts; embeddings vs attention vs MLP vs norms;
each layer's fraction of total bytes. This map is what makes layer-by-layer
residency choices informed rather than blind.

## Prediction-first method

Before each sweep point, the predicted decode tok/s is computed from measured
hardware bandwidth (bytes that must be read from SSD per token ÷ measured SSD
GB/s) and logged in `RESEARCH.md`. The measurement then confirms or embarrasses
the prediction. Wrong predictions are kept and annotated, not deleted.

## Phases

- **Phase 0: Machine ground truth:** microbenchmark the M3 Max itself: RAM
  bandwidth, SSD sequential-read bandwidth, mmap fault throughput. Written
  predictions for the sweep derived from these numbers before Phase 2 begins.
- **Phase 1: Baseline + dissection:** stock Gemma benchmarked under the contract;
  checkpoint mapped tensor-by-tensor by `dissect.py`.
- **Phase 2: Residency sweep:** the custom streaming loop; layer-by-layer RAM/SSD
  splits; the throughput-vs-residency curve; threshold crossings identified.
- **Phase 3: Head games (stretch):** Gemma's attention weights sliced per-head;
  head-level residency and/or head ablation, measuring memory saved vs output
  quality lost. Explicitly out of scope until Phases 0–2 are complete.

## Stack

Python + MLX: `mlx`, `mlx-lm`, `safetensors`, plus plotting. Managed with `uv`.
No C++ unless the experiment outgrows Python. Apple Silicon (M3 Max) only.

## Error handling

Experiments fail loudly: a benchmark run that cannot collect a metric aborts and
reports why, rather than recording a partial row. No fallback values, no silently
skipped sweep points; a missing point is recorded as missing with its error.

## Testing

- `dissect.py` verified against the checkpoint's own totals (sum of per-tensor
  bytes must equal file sizes).
- The custom loop verified for correctness before any sweep: with all layers
  resident, its outputs must match `mlx-lm` token-for-token on the fixed prompt
  set (greedy decoding). A streaming run at any split must produce identical
  tokens to the all-resident run; residency must never change the math.
- Benchmark harness sanity-checked by running the baseline twice and confirming
  run-to-run variance is small before trusting comparisons.

## Success criteria

1. A table/plot of resident-set size vs decode tok/s across the sweep.
2. A documented minimum-RAM floor for usable (≥15 tok/s) inference.
3. A `RESEARCH.md` where every sweep point's prediction was logged before its
   measurement, right or wrong.
