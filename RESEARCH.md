# Research Log

How the memory-residency sweep became a package, and what turning a
resident-weight budget into an OS-enforced peak taught me: the eviction that
bounds the resident set does not bound the peak, one metric lied by construction,
and the honest number was the one nobody had sampled. Every figure below is
Measured; predictions were locked before their measurements where a gate existed.

## Inheritance: what the research programme established

This package is the applied end of a larger research programme; the full
forensic log of the experiments below now lives in this repo under `research/`.
This package inherits four results from that programme and ships two of them. Layer streaming: assign the last n of Gemma 3 4B QAT 4-bit's 34
layers to disk, load them lazily each token, evict after: bit-identical outputs
at every one of nine sweep points, with a measured warm frontier of 15.71 tok/s
at a 1.923 GB resident-weight figure down to 6.28 tok/s with only embeddings,
head, and norms held. The activation census: Gemma's MLP gates run 70–90%
negative, so swapping `gelu` for `relu` inside a few gates turns near-zeros into
exact zeros for free: 79% exact zeros at +0.69% held-out NLL and 0.089 nats KL,
no training, an adversarial review confirming a ~59× separation from the
unpatched model. And two negative results the research programme spends most of its
words on: a fluid-membrane router that needed ~990 MB/token to stay
quality-admissible (4.48 tok/s against a 15.71 target) and died at its own
referee, and a recovery distillation that bought KL 5.01 → 1.02 in ~1.5 h and
then regressed, its floor ~7× above the 0.15 gate.

Two things did not survive the crossing into a package unchanged. The census
verdict needed a gate before it could become a default flag (§ the gate). And the
1.923 GB floor was resident weight bytes, not a process peak, which the package
only discovered by sampling the metric the sweep never had (§ the discovery). The
deeper record, including the membrane and distillation post-mortems, is in
`research/RESEARCH.md` and `research/REPORT.md`; this log stays with
what this repo measured.

## The gate (2026-07-04): ranked-8 vs even-8 surgery layers

The census said early layers are the most ReLU-amenable, but clustering the swap
on adjacent early layers risks compounding damage through the residual stream. So
before shipping a default surgery set, a preregistered gate compared the eight
most gate-negative layers against eight evenly-spaced ones. Predictions were
locked (integrity-block verified `INTEGRITY_OK`) before any measurement, winner
defined as lower `kl_vs_original`, tiebreak lower held-out NLL delta.

Measurement 1: a gate-negativity census on the *unmodified* model (25 prompts ×
64 tokens, GeGLU forward preserved). Top-8 layers by fraction of negative gate
pre-activations, descending: L2 0.953, L3 0.950, L1 0.945, L6 0.914, L5 0.912,
L4 0.898, L23 0.866, L33 0.865 → `ranked_top8 = [1, 2, 3, 4, 5, 6, 23, 33]`.

Measurement 2: two full evals:

| set | zeros (operated) | KL vs original | wikitext ΔNLL | held-out ΔNLL |
|---|---|---|---|---|
| ranked-8 `[1,2,3,4,5,6,23,33]` | 0.916 | 0.1664 | +3.5% | −6.9% |
| even-8 `[0,4,8,12,17,21,25,29]` | 0.796 | 0.2499 | +9.2% | +4.9% |

Prediction outcomes, scored against the locked file:

- **P1: CORRECT.** 7 of the neg-frac top-8 fall in the post-surgery revival
  top-10 by zero-frac (only L23 falls outside, at revival rank 16). Predicted
  ≥6; measured 7.
- **P2: CORRECT.** ranked-8 KL 0.1664 < even-8 0.2499. The risk this gate
  existed to measure (that clustering the swap on early layers compounds damage
  worse) did *not* materialise; clustering on the most-amenable early layers
  helped.
- **P3: CORRECT.** Both stay in the free regime on held-out NLL (ranked −0.069,
  even +0.049, both ≤ 0.05), with ranked comfortably negative.

Ranked-8 is lower on the primary metric and lower on the tiebreak, so no tiebreak
is needed: it wins outright and becomes the default `--surgery ranked:8`; even-8
stays behind a flag.

**Predictions (P1–P3):** CORRECT · CORRECT · CORRECT.
GATE_VERDICT: RANKED_WINS

## The discovery: the eviction that never bounded the peak

Integration testing against the real model refused the memory claim, and this is
the centre of the log. The first package design evicted *between tokens*: run the
whole forward, then install fresh lazy handles so the streamed layers' buffers
drop before the next token. Outputs were byte-identical to dense and the resident
*weights* looked right: 1.614 GB at rest with 26 layers streamed, the residency
mechanism genuinely releasing the 26 layers' ~1.38 GB. But the measured
`phys_footprint` peak sat at ~3.25 GB regardless of how many layers were streamed:
dense 3.257 GB, budget-2G 3.248 GB, ssd26 3.248 GB. Streaming was buying nothing
on the number that matters.

Two things were going on, and both had been invisible to the sweep. First, the
sweep measured USS/RSS, which undercount Metal buffer allocations, so the
accounting that looked fine was reading the wrong meter. The research programme's
1.923 GB was a resident-weight-byte budget computed by construction (`fixed
0.755 GB + 0.0531 GB × 22 layers`), never a sampled peak. The honest metric is
`phys_footprint` (`ri_phys_footprint` via libproc, the Activity Monitor number).
Second, evicting between tokens means every streamed layer's weights are
simultaneously live during the forward that uses them: within one forward all 34
layers materialise before any eviction runs, so the peak is the *sum*, not the
*max*. No `overhead_bytes` tuning could fix this: the gap is peak-vs-at-rest
transient, not a fixed constant, and raising the overhead only trips the
resident-floor guard instead.

The fix is staged per-layer eviction. Each streamed layer is re-typed to a
subclass whose forward runs the real layer, forces an `mx.eval` boundary on its
output **and** its KV-cache update (the cache holds attention-weight references
until evaluated), then re-installs the lazy shard handle before returning, so
that layer's weights drop before the next streamed layer loads. Eviction moves
from per-forward to per-layer, and decode peak becomes the resident set plus
exactly one streamed layer.

Before/after (this machine, warm, 32 tokens), measured across the staged-eviction
change in the build sequence and recorded in the task-12 integration report:

| config | between-token peak | staged peak | between-token tok/s | staged tok/s |
|---|---|---|---|---|
| dense | 3.26 GB | 3.26 GB | 127 | 127 |
| ssd12 | 3.25 GB | 2.67 GB | 29.9 | 25.4 |
| ssd26 | 3.25 GB | 1.92 GB | 15.0 | 12.6 |

The true peak now sits at the budget (ssd26 = 1.92 GB < 2G) instead of above it.
Cost: ~15% throughput, the eval boundaries serialising what MLX would otherwise
overlap. The research programme's 15.71 tok/s "at 1.9 GB" matches the old 15.0 tok/s,
but that was 1.9 GB of at-rest weights while the actual peak was 3.25 GB. The
eviction that matters is the one inside the forward, not the one between tokens.

## Measurement honesty

Three places where the naive measurement would have lied, recorded so the next
person does not trust them.

- **mmap residue.** `phys_footprint` counts the safetensors mmap's file-backed
  pages, and after a model is dropped mlx reports `active=0, cache=0` while the
  footprint stays up, ~0.3 GB per in-process `load()`, accumulating across a
  test suite's repeated loads (3.25 GB fresh vs ~3.93 GB in-suite for the same
  config). `run_generate` reclaims mlx's Metal pool on entry, which bounds
  *mlx-tracked* memory but cannot release the OS-level mmap residue. So the one
  absolute-footprint assertion runs its generation in a fresh subprocess; the
  2.3e9 threshold is unchanged, only the invocation is isolated. Adjudicated
  honest because a fresh process *pre-redesign* also peaked at 3.25 GB: the
  isolation removes inherited residue, not the finding.
- **The SSD counter reads zero warm.** On an idle machine the page cache holds
  the streamed shards, so `disk_read_bytes` reads near-zero for warm runs,
  greedy and speculative alike. The speculative saving is therefore carried as
  the measured throughput ratio (11.55 → 34.14 tok/s, 2.96×), a conservative
  floor on the sweep-count reduction, not as a fabricated bytes-per-token figure
  the counter cannot support. The raw per-token SSD saving surfaces only cold.
- **The dense-throughput gap.** This harness measures dense at ~100 tok/s
  (100.02, re-run 101.44); the research programme measured 51.1 tok/s for the same
  model on this machine on 2026-07-02 under a harness with a background sampler
  thread and a pinned older mlx. The ~2× gap is attributed to harness and
  mlx-version drift and left unreconciled; stated, not smoothed.

## Independent verification (2026-07-04)

A read-only agent, no source or git touched, loaded one model at a time and
teacher-forced a shared token sequence through each config; footprints measured
in fresh subprocesses via the package's own isolation.

Logit-level equivalence (5 prompts, 33 positions each):

| config | cos min | cos mean | max\|Δlogit\| |
|---|---|---|---|
| streamed ssd12 | 1.0000000 | 1.0000000 | **0.0** |
| streamed ssd26 | 1.0000000 | 1.0000000 | **0.0** |

Not cosine≈1. Identical. The streamed model's logits are numerically equal to
the dense model's across factual, reasoning, creative, instruction, and code
prompts, and greedy generation is byte-identical 5/5. Footprint under a 2G budget
measured 1.921 GB in a fresh subprocess at 10.8 tok/s (128-token run incl.
prefill), under budget and under the 2.01 GB bench claim. Surgery `ranked:8`
behaved as an intended lossy transform: cosine 0.796 min / 0.959 mean with
coherent output and zero-frac 0.9215. The only >10% deviation was dense
throughput measuring *faster* than claimed (116 vs ~100 tok/s). Favourable.

VERDICT: WORKS_AS_CLAIMED.

## The chat cache

The multi-turn REPL keeps one KV cache across turns and feeds only the delta.
On the real Gemma template, turn 2 fed 13 tokens against a 28-token full
re-template: the persistent cache genuinely carried turn 1's prefix, the
assertion `13 < 28` passing with real margin, not a weakened one. Correctness is
held by a loud fallback: forcing a diverged template prefix triggers a full
re-prefill of the same history, and at temperature 0 that path produced text
byte-identical to the cached path. Cached feeding and full re-prefill agree
exactly, so the fast path is never trading correctness for the token count it
saves.

## If doing this again

Sample the peak before you believe the budget. The whole detour came from
trusting a number computed by construction instead of one charged by the OS: a
resident figure that read right for the wrong reason, a between-token eviction
that bounded the set and not the peak, an `overhead_bytes` knob that could not
have worked. Two figures can both be honest and still describe different things: a
budget you add up is an intention about which weights stay resident, and a peak
you sample is the memory the machine actually held at once. The OS bills the
second. Ship against the one it bills.
