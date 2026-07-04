# How gemma-streaming got to ~2 GB

This is the condensed arc, for a reader who has not seen the full research
programme under [`research/`](../research/). It
covers what the research found, what it cost, and how those findings became a
package. Every number here is copied from the research log; where the package's
own benchmark differs from the research machine's sweep, both are labeled.

## The question

If the SSD is cold storage and RAM is the workbench, how much of a model can
live in the warehouse before decode stops being usable? Every decode token reads
every weight once, so throughput is bounded by bytes-readable-per-second over
bytes-per-token. On the research machine (Apple M3 Max, 48 GB) RAM moves
365.85 GB/s and the SSD moves 4.54 GB/s single-stream (Measured), so the cliff
looked computable in advance. Predictions were locked before every measurement,
on the theory that being wrong in writing is the only way to notice.

The machine taught two lessons the arithmetic missed.

## What the sweep found

Gemma 3 4B QAT 4-bit, 34 layers, 2.56 GB of text weights. Assign the last n
layers to disk, load them lazily each token, evict after. Outputs stayed
bit-identical to the dense baseline at every one of nine sweep points, and the
frontier came out (Measured, warm):

- dense baseline: 51.10 tok/s
- usable floor (≥15 tok/s): 1.923 GB resident → 15.71 tok/s
- fully streamed (embeddings, head, norms only): 0.755 GB resident → 6.28 tok/s

Then the first surprise. The fully-streamed run should have read
1.806 GB × 128 tokens ≈ 231 GB from disk. It read 3.83 GB. The macOS unified
buffer cache served roughly 98% of the "SSD" reads from RAM: the model had been
predicted against a two-tier hierarchy and measured a three-tier one. Every
streamed point beat its locked prediction by 1.6–2.5× for exactly this reason.
On an idle machine the page cache is the steady state; under memory pressure it
is the first thing evicted. So every warm number is an optimistic bound, and the
cold sweep (which needs `sudo purge` and therefore a human) is still the one
outstanding test. This is why the package labels every bench row warm or cold
and ships a `--cold` regime.

## The free sparsity

The second finding was cheaper and more durable. Gemma's MLP gate
pre-activations run 70–90% negative, so its GeGLU had been computing near-zero
contributions for most neurons all along. Swapping `gelu` for `relu` inside four
gates made those near-zeros exact: 79% exact zeros per token at +0.69% held-out
NLL and 0.089 nats KL, with no training. An adversarial review confirmed the
separation: 0.0133 mean zero fraction unpatched against 0.71–0.90 operated, a
~59× gap.

Choosing which layers to operate mattered. A preregistered gate compared the
eight most gate-negative layers (`ranked`, `[1,2,3,4,5,6,23,33]`) against eight
evenly-spaced ones (`even`). Ranked won on every axis: KL 0.166 vs 0.250, 91.6%
exact zeros vs 79.6%, held-out NLL −6.9% vs +4.9%. That verdict is what the
package ships as `--surgery ranked:8`.

The limit was measured too. On evenly-spaced layers the held-out NLL delta walks
−2.2% at 4 layers, −3.2% at 8, +11.9% at 16, +36.6% at 24, +98.4% at all 34:
gibberish, `The sky is blue because it is blue.` on loop. The crossover sits
between 8 and 16: the per-layer errors compound through the residual stream
instead of staying additive, ~16× worse than the linear hope. So K ≤ 8 is a hard
rule, not a default. And the sparsity buys no speed: isolated sparse-matmul
dispatch bottoms out at a ~185–201 µs floor per call that no zero fraction
reduces. Surgery is a memory and architecture result.

## What did not survive

Two larger plays failed, and the research programme spends most of its words on them.
A *fluid membrane* (neuron-block residency routed by co-activation) died at its
referee: 81% of neuron blocks are needed to cover 90% of activation mass, so
quality-admissible routing would fetch ~990 MB per token for a predicted
4.48 tok/s against a 15.71 tok/s target. Even with every favourable assumption
stacked, 1.21–1.24, still under the gate. Designed, refuted, runtime never built.
And *recovery distillation* of a fully-operated model bought one order of
magnitude (KL 5.01 → 1.02 in ~1.5 h), then regressed monotonically while
training loss kept falling; the adapters converge toward matching the
wikitext-teacher, which is not the same place as being Gemma. The KL floor of
1.02 sits ~7× above the 0.15 gate. Both are the reason the package ships the
local sparsity (`ranked:8`) and layer streaming, and not full surgery.

One metric lied along the way: at a checkpoint emitting looping gibberish,
held-out NLL came out *negative* (9.5% better than the original) because bare
prompts are out-of-distribution for an instruction-tuned model and a collapsed
model is confidently unsurprised by filler. The preregistered rule held: when
metrics pass while transcripts read as degraded, the transcripts win.

## From sweep to package: the eviction that did not bound peak

The research sweep proved streaming produced bit-identical output at a
lower resident-weight figure. Turning that into a package surfaced a problem the
sweep's resident-weight accounting had hidden.

The first package design evicted between tokens: run the whole forward, then
drop the streamed layers before the next token. It produced correct output and
the resident *weights* looked right, but the measured `phys_footprint` peaked at
~3.25 GB regardless of how many layers were streamed. Streaming was buying
nothing on the number that matters. Two things were going on. First, USS and RSS
undercount Metal buffer allocations, so the accounting that looked fine was
reading the wrong meter; the honest number is `phys_footprint`, the one Activity
Monitor shows. Second, evicting between tokens means every streamed layer's
weights are simultaneously live during the forward that uses them: the peak is
the sum, not the max.

The fix is staged per-layer eviction. Each streamed layer's forward now ends at
an eval boundary on its own output and KV-cache update, then re-installs a fresh
lazy handle before returning, so that layer's weights drop before the next
streamed layer loads. Decode peak becomes the resident set plus exactly one
streamed layer. It cost ~15% throughput (the eval boundaries serialize what MLX
would otherwise overlap) and it is the whole reason the budget flag means
anything: without it, `--memory-budget 2G` bounded nothing.

The package's own benchmark, on its own machine, measures the dense baseline at
100.0 tok/s / 3.37 GB peak and the warm 2G streamed configuration (26 streamed
layers) at 11.6 tok/s / 2.01 GB peak, reading 1.38 GB from the SSD counter over
640 tokens. Different silicon and thermal state than the research sweep, same
shape: streaming trades throughput for a footprint the peak meter actually
confirms. The cold row is still pending a human with `sudo`.

## What shipped, and what is still open

Shipped: layer streaming under a budget with bit-identical output, `ranked:8`
zero-training sparsity, speculative verification that divides streamed
disk-bytes-per-token by the mean accepted draft length, and a benchmark that
reports the honest footprint labeled warm or cold. Open: the cold sweep (the
true test of every streaming prediction), sub-4-bit streamed layers, and a
partial-surgery hybrid. The load-bearing lesson is unchanged from the research
programme: bytes-per-token beats latency-hiding everywhere, and the plays that
survived all reduce what is read, not how it is scheduled.

The append-only forensic log with locked predictions is
[`research/RESEARCH.md`](../research/RESEARCH.md); the cited deep-dive is
[`research/REPORT.md`](../research/REPORT.md).
