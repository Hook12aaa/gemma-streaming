# Memory Deep-Dive: Research Report

How a Gemma 3 4B residency sweep on an M3 Max produced a usable-RAM floor of
1.92 GB, why every streamed prediction was beaten by 1.6–2.5× for a reason we
did not put in the model, why our own explanation of the memory numbers turned
out to be wrong, and what the literature says we should play next.

Companion to `RESEARCH.md` (the experiment log). Every load-bearing claim is
tagged Measured / Estimated / Inferred. External claims cite their source;
community sources are marked as such.

## The numbers

Gemma 3 4B QAT 4-bit, 34 layers, 2.56 GB text weights (vision tower excluded),
5-prompt greedy corpus, M3 Max 48 GB (RAM read 365.85 GB/s, SSD 4.54 GB/s,
all Measured, `.residency/machine.json`).

| RAM-resident weights | streamed layers | decode tok/s (Measured, warm) | predicted (locked) | disk reads |
|---|---|---|---|---|
| 2.56 GB | 0 | 46.9 | 51.10 | 0.15 GB |
| 2.35 GB | 4 | 29.5 | 15.45 | n/a |
| 1.92 GB | 12 | 15.7 | 6.45 | n/a |
| 1.71 GB | 16 | 11.9 | 4.99 | n/a |
| 0.76 GB | 34 | 6.3 | 2.48 | 3.83 GB |

Outputs were bit-identical to the stock baseline at every point (Measured,
per-point `IDENTITY_VERIFIED`). The usable floor (≥15 tok/s) sits at 1.92 GB
resident, warm. The cold sweep is still pending (`sudo purge` needs a human);
until it runs, every verdict below the baseline row is INCONCLUSIVE, not PASS.

## What the prediction missed: the page cache is a second memory tier

The locked model assumed every streamed byte pays the SSD price every token:
34 streamed layers × 1.81 GB × 128 tokens ≈ 231 GB read per benchmark run
(Estimated). The machine actually read 3.83 GB from disk (Measured,
`disk_read_bytes`): about two passes over the streamed weights. The other
~98% of reads were served by the macOS unified buffer cache out of RAM.

The mechanism, from the research pass: XNU keeps file-backed pages in the same
physical page pool as everything else and treats free RAM as wasted, so a
3 GB checkpoint read once stays resident indefinitely on an idle 48 GB machine
(community-sourced but consistent with Apple's kernel docs:
https://developer.apple.com/library/archive/documentation/Darwin/Conceptual/KernelProgramming/vm/vm.html,
https://blog.greggant.com/posts/2024/07/03/macos-memory-management.html).
Clean file-backed pages are also the *first* thing evicted under memory
pressure (no write-back needed), which means:

- On this machine, idle, the warm numbers are the steady state, not a fluke.
- On an 8–16 GB Mac, or next to a browser and an IDE, the same design
  collapses toward the cold numbers, because the cache working set gets
  evicted between decode steps (Inferred from documented pressure mechanics;
  community threshold claims of ~70% memory utilisation are directional only).

So "streaming from SSD" on macOS is really a three-state system (MLX-resident,
page-cache-resident, on-disk), and our experiment only ever measured the
middle state. llama.cpp's default mmap loading exploits exactly this middle
state on purpose (https://github.com/ggml-org/llama.cpp/discussions/638). We
rediscovered its mechanism by accident, from the eviction side.

## What we got wrong in our own log

Counted honestly: two of the three explanatory claims we wrote into
RESEARCH.md survive; one does not.

### 1. "mlx-lm loads weights via mmap": wrong

RESEARCH.md explains the USS/RSS gap (0.41 GB vs 1.46 GB at baseline) by
saying mlx-lm mmaps the safetensors file. That was Inferred, and the source
says otherwise: MLX deliberately does **not** mmap. `mx.load` builds a lazy
`Load` graph node per tensor and, on first eval, reads bytes with
`read()`/`pread()` through a `ParallelFileReader` (32 MB chunks, thread pool)
into MLX-allocated memory (`mlx/io/load.cpp`). A maintainer states the reason
directly: "we can't mmap memory in a way that makes it available for the GPU
as well." A GPU touching an unfaulted page stalls the command buffer, and an
mmap prototype ran a 70B model at 0.025 tok/s
(https://github.com/ml-explore/mlx/discussions/615).

Two consequences. First, the warm speedup still stands (the `read()` calls
were served by the page cache, which is why disk counters stayed near zero),
but the pages are cache-resident, not process-mapped. Second, the USS gap
needs a different explanation: the weights live in Metal buffer allocations
whose accounting `psutil` attributes differently from ordinary anonymous
memory, and MLX's own counters (`mx.get_active_memory()` ≈ 2.6 GB) see them
while USS does not. The honest per-process metric on macOS is
`phys_footprint` (`task_info`/`footprint(1)`), which is what Apple's own
tools report and what a follow-up should sample
(https://developer.apple.com/documentation/kernel/task_vm_info_data_t/1553210-phys_footprint).
Lesson repeated from qwen3-mlx: an internally consistent inferred explanation
is not a measured one.

### 2. The USS ≤ 2 GB threshold: passed trivially, therefore meaningless as locked

Every sweep point passed the memory threshold, including the all-resident
baseline. A threshold that cannot fail is not measuring anything. The locked
metric was honest to the letter of the spec and useless in practice; the
follow-up should lock `phys_footprint` plus `mx.get_active_memory()` instead
(both Measured-capable), and report OS-level and allocator-level numbers side
by side, because under partial residency they diverge by design.

### 3. The serial-read prediction model: right shape, wrong tier

The model predicted a monotone collapse toward 2.48 tok/s; reality collapsed
monotonically toward 6.3 tok/s. Ratio drift is uniform (1.6–2.5×) and fully
explained by the cache tier. The cold sweep is the model's real test and it
has not run yet. Preregistering the tolerance bands (±30% PASS band) did its
job: it forced INCONCLUSIVE rather than letting us claim wins.

## How the machinery actually works (what we now know)

- **Bytes move at first eval, not at load.** `mx.load` is graph-lazy, not
  OS-lazy. The read happens on whatever thread/stream evaluates the tensor:
  in our loop, serially inside the forward pass. That serial read is the
  entire streaming overhead (Measured indirectly: warm full-stream 6.3 tok/s
  = 159 ms/token vs 19.6 ms/token compute).
- **Quantized kernels read packed weights directly.** `qmm`/`qmv` dequantize
  in-shader; bytes-per-token equals checkpoint bytes, no shadow copy
  (source-verified, `mlx/backend/metal/quantized.cpp`).
- **The eviction levers are documented and stable.** `mx.clear_cache()` (what
  we use), `mx.set_cache_limit(0)` (standing alternative, worth an ablation),
  `mx.set_memory_limit()` (soft ceiling: set it below model size to make the
  streaming path load-bearing), and `mx.set_wired_limit()` (macOS 15+, pins
  resident bytes against OS eviction: the tool for "hot layers stay, cold
  layers stream"): https://ml-explore.github.io/mlx/build/html/python/metal.html.
- **Overlap is possible but hand-built.** `mx.async_eval` plus a dedicated
  CPU stream (`mx.new_stream(mx.cpu)`) is the documented way to schedule layer
  N+1's load concurrently with layer N's GPU compute
  (https://gist.github.com/awni/4beb1f7dfefc6f9426f3a7deee74af50). Nobody has
  published doing this for disk loads; MLX threads are explicitly not safe for
  this, streams are the supported route
  (https://github.com/ml-explore/mlx/discussions/1448).
- **Upstream wants exactly this and hasn't built it.** Open, uncommented
  feature requests ask for on-disk weight streaming with LRU + N+1 prefetch
  (https://github.com/ml-explore/mlx/issues/2878) and SSD expert streaming
  with prefetch-next-layer's-experts (https://github.com/ml-explore/mlx-lm/issues/1438).
  Our working evict-per-token prototype is prior art for both.

## What the field knows that we can use

- **Apple, LLM-in-a-Flash** (https://arxiv.org/abs/2312.11514): the closest
  published analog. Its big win is not scheduling but *not loading*: a
  low-rank predictor fetches only FFN neurons expected to activate (ReLU
  sparsity, ~97% on OPT), windowing caches the recently-active set, and
  row-column bundling makes flash reads sequential. 4–5× over naive on an
  M1 Max CPU. Caveat for us: Gemma 3's GeGLU has no free ReLU sparsity; the
  general form is Deja Vu-style contextual sparsity
  (https://arxiv.org/abs/2310.17157), which must be re-validated per
  architecture (Inferred).
- **Speculative decoding is a bandwidth amortizer, not just a latency trick.**
  In a weight-bound regime the streamed bytes per forward pass are constant
  regardless of how many tokens the pass verifies. A resident draft model
  proposing k tokens per streamed verification pass divides SSD bytes per
  generated token by ~k. Lever (https://arxiv.org/html/2605.16786) measured
  the same setup on flash-bound mobile hardware: 91% of latency was I/O, and
  speculative verification gave 2.93× over autoregressive streaming.
- **Prefetch alone is weak when I/O dominates.** DeepSpeed ZeRO-Inference's
  engineered NVMe prefetch bought 1.13–1.21×
  (https://www.deepspeed.ai/2022/09/09/zero-inference.html). Our own numbers
  agree: compute is 19.6 ms/token against ~139 ms/token of warm read+copy, so
  perfect overlap saves at most ~12% at full streaming (Estimated). Overlap
  matters only after the byte count comes down.
- **Sub-4-bit quantization moves the ceiling linearly.** AQLM / QuIP#-class
  2–2.5-bit methods are usable at documented small quality cost
  (https://arxiv.org/abs/2401.06118); 4-bit → 2.5-bit ≈ 1.6× fewer streamed
  bytes, stacking with everything else.

## What we play next (ranked, each with a preregisterable mechanism)

| # | Play | Mechanism → predicted effect | Effort | Confidence basis |
|---|---|---|---|---|
| 1 | Cold sweep (blocked on user: `sudo purge`) | Tests the locked 2.48 tok/s floor; turns 8 INCONCLUSIVEs into PASS/FAIL | minutes | Measured method exists |
| 2 | Resident 270M draft + streamed 4B verify (speculative) | k≈3 accepted → streamed passes per token ÷3 → cold ~2.5→~7 tok/s, warm 6.3→mid-teens (Estimated) | days | Lever paper, 2.93× on flash-bound hardware |
| 3 | Hot/cold layer policy + `set_wired_limit` | Wire the always-hot set, stream the rest; measure the policy frontier vs our naive last-n | day | documented API; our sweep gives the curve to beat |
| 4 | 2.5–3-bit streamed layers (mixed precision: resident 4-bit, streamed 2.5-bit) | streamed bytes ×0.6 → cold floor ×~1.6 (Estimated) | days | AQLM/QuIP# results; quality cost must be measured |
| 5 | N+1 prefetch on a CPU stream via `mx.async_eval` | serial → max(load, compute): ≤12% at current byte counts, larger after #2/#4 shrink t_load toward t_compute | days | documented primitives, no published prior art: genuinely open |
| 6 | GeGLU contextual-sparsity probe (Deja Vu-style) | If Gemma's FFN activations are predictably sparse, stream only predicted-active rows; potential multi-× byte cut, may be a clean null | week+ | Inferred: highest risk, highest ceiling |

The ordering follows the qwen3-mlx lesson: reduce the bytes before hiding the
latency. #2 and #4 shrink bytes-per-token; #5 only pays once they have.

**Outcome update (2026-07-02, membrane experiment):** #6 was run first as the
"fluid membrane" experiment and returned a clean, adversarially-verified null
(NO_GO at the preregistered gate). Gemma 3 4B's GeGLU census is flat: 81% of
neuron blocks are needed to cover 90% of activation mass (Measured), so the
only quality-admissible threshold fetches essentially the whole MLP every
token (~679–990 MB/token), capping the design at ~0.28–0.38× of the
layer-streaming targets; the null survives perfect prefetch overlap and the
most optimistic fetch bandwidth stacked (1.21–1.24× < 1.30 gate). Two durable
positives came out of Phase B regardless: parallel random SSD reads reach
12.88 GB/s at qd32 (2.8× the single-stream number all earlier predictions
used, so the cold-regime ceiling moves accordingly), and `gather_qmm` carries
~195 µs/call dispatch overhead, which rules out fine-grained per-layer
gathered matmuls at decode granularity on this stack. #2 (speculative
decoding) and #4 (sub-4-bit) are now the live plays. Full trail: RESEARCH.md
membrane section + predictions/MEMBRANE_PREDICTIONS.md (locked).

**Outcome update (2026-07-02, surgery experiment):** the ReGLU-surgery probe,
swapping Gemma's GeGLU for ReLU-family gating on four operated layers (4/12/20/28),
then LoRA-fine-tuning to recover quality, returned a scripted **GO** at the
preregistered gate (`zero_frac_operated_mean >= 0.60` AND
`heldout_nll_delta_rel <= 0.02`), and every logged checkpoint qualifies. The
decisive finding: the GO is carried by **day-0, before any training**: the
activation swap alone yields 79% operated-neuron sparsity at +0.69% held-out NLL
and KL 0.089 to the original (Measured, evals.jsonl step 0). Sparsity on Gemma is
essentially **free**. Training at this LoRA configuration then neither amplifies
the sparsity (final operated zeros 0.792, flat, P2 inconclusive) nor preserves
fidelity: KL to the original grows monotonically 0.089 → 0.850 across the ~2h run
(P5 fail: predicted 0.05–0.15) while held-out NLL "improves" only because the
adapters fit the wikitext training distribution (`wikitext_nll_delta_rel` −25%).
Recommendation for the next
spec: run **full-model surgery at day-0 with no training** as the starting point,
and re-run the membrane GO gate on the resulting full-model operated census. Full
trail: RESEARCH.md surgery section + predictions/SURGERY_PREDICTIONS.md (locked).

## What I learned

The experiment set out to measure a two-tier memory hierarchy and discovered
it was standing on a three-tier one. The prediction model was not wrong about
the SSD; it was wrong about which tier the reads would land in, and the only
reason we know that is the `disk_read_bytes` counter we almost didn't include
in the benchmark contract. Same lesson, third project in a row: the counter
that tells you *how much data actually moved* settles arguments that
wall-clock numbers and source-reading cannot. And one new lesson: our own
written explanation of a measured number (the mmap claim) went unchallenged
through eleven review gates because it was plausible and load-bearing for
nothing: the gates checked numbers, not prose. Explanations need sources too.

## Confidence register (load-bearing claims)

| Claim | Tag | Source |
|---|---|---|
| Warm sweep numbers, identity, disk reads | Measured | `.residency/results/*.json`, RESEARCH.md Phase 2 |
| 231 GB would-be cold reads at n=34 | Estimated | bandwidth arithmetic, RESEARCH.md |
| MLX does not mmap; read()/pread() loader | Measured (source-read) | mlx/io/load.cpp, discussion #615 |
| USS gap caused by mmap | RETRACTED (was Inferred) | superseded above |
| Page cache served ~98% of streamed reads | Measured (counter) + Inferred (mechanism) | disk_read_bytes; XNU docs |
| Warm floor collapses under memory pressure / small RAM | Inferred | documented eviction policy; community reports, unmeasured |
| Speculative decoding divides streamed bytes by k | Estimated | regime arithmetic; Lever paper (measured, different hardware) |
| Prefetch ceiling ~12% at current byte counts | Estimated | 19.6 ms compute vs 159 ms/token full-stream |

Cold-regime command, still pending:
`uv run python -m residency.sweep --points 0 4 12 22 34 --regime cold`

## Revival postscript: the full-surgery route dies at its own gate (R2)

The ranked play "full-model surgery at day-0" (from the S-series bottom line)
was run and killed by its preregistered quality gate. Swapping all 34 MLPs to
ReGLU with no training gives 83.35% operated zeros (better than the 75–82%
estimate) but costs **+98.35% heldout NLL** (KL vs original 5.01, wikitext
NLL +175%) against a 5% bound: **ABORT_QUALITY**, so the nucleus build,
re-shelving, and membrane rerun (R3–R6) never ran. The 4-layer day-0 result
(+0.69% NLL) does not extrapolate: per-layer swap error compounds through
the residual stream rather than adding. The census of the failed model is
archived (`.residency/revival/census_step0.npz`: concentration@90 = 0.824,
persistence lag_1 = 0.558 at mid-τ) but is not a viable-model census. Full
numbers and the Dead End entry: RESEARCH.md "Revival, Task R2".

## Recovery postscript: distillation buys one order of magnitude, then diverges (D1–D6, PARTIAL_RECOVERY)

The full-surgery model that died at the R2 quality gate (KL 5.01, gibberish)
was handed to a recovery-distillation run: KL-distill the full 34-layer ReGLU
student back toward the stock teacher with a 20.89M-parameter LoRA over a 30M-
token wikitext store, ~12h on the M3 Max across two segments. The verdict is
**PARTIAL_RECOVERY** (`scripts/check_recovery.py`, curve in
`docs/recovery_curve.png`). Recovery training at laptop scale recovers **one
order of magnitude of fidelity (KL 5.01 → 1.02 best at step 2629, gibberish →
coherent English) then diverges structurally**: KL bottoms at step 2629
(~1.5h) and regresses monotonically to 1.19, and a deliberate 10× lr drop in
segment 2 (1e-4 → 1e-5) failed to arrest it, so the divergence is
lr-independent, not a step-size artifact. The G1 FULL_RECOVERY gate (KL ≤ 0.15)
is never approached (the 1.02 floor sits ~7× above it), so **G1 was never met
and the membrane referee it gates was never triggered**. The transcripts
confirm the number: the best-era model writes fluent, connected English with
correct named entities but only paraphrases the teacher (greedy agreement stays
at noise, ~0.04 throughout), and the final era stays grammatical while drifting
factually. The one durable positive is P4: **the day-0 free sparsity (~0.87)
survives the entire recovery run unchanged**. Sparsity and teacher-fidelity are
decoupled on this architecture, which matters for any future streamed-sparsity
play. (Annotations: P1 PASS, P2 PASS, P3 FAIL-beat, P4 PASS, P5 FAIL, P6 FAIL,
G1 FAIL; RESEARCH.md "D6 close-out".)

**What this closes, and what stays live.** Full-model ReGLU + membrane is not
reachable by this recovery objective at this compute: it needs either bigger
recovery compute or a different recovery objective (broader corpus, more adapter
capacity, or a curriculum that does not overfit teacher-matching on the training
distribution after the rapid recovery phase). It is named here as **future work, not
a failure of the approach**. The memory program's remaining live plays are the
frozen-model ones: **#2 speculative decoding** (resident 270M draft + streamed
4B verify) and **#4 sub-4-bit streamed layers**, plus **partial surgery on a
small free-layer budget (N ≤ 8)**, which the surgery arc showed is quality-
admissible at day-0. The membrane/full-ReGLU route is shelved behind the
recovery-compute barrier. Full trail: RESEARCH.md "D6 close-out" +
`predictions/RECOVERY_PREDICTIONS.md` (locked).
