# gemma-streaming

Run Gemma 3 4B QAT 4-bit on Apple Silicon with a decode footprint bounded at 2 GB, streaming most of the model's layers from SSD one at a time. Bit-exact against the dense model (max|Δlogit| = 0, verified) at 11.6 tok/s warm, 34.1 tok/s with a 1B speculative draft, against ~100 tok/s dense.

![demo](docs/demo.gif)

The interesting part is not the 2 GB. It is what bounding it took: the obvious design (evict each layer after it runs, between tokens) never bounds the *peak* at all. Every layer still materialises inside a single forward, so the process sat at ~3.25 GB regardless of budget. The peak only comes down when you evict each streamed layer *inside* the forward, before the next one loads, and that costs about 15% throughput. [RESEARCH.md](RESEARCH.md) has the log: what worked, what was wrong, and the numbers that decided both.

**Status:** 0.1.0 · Apache-2.0 (code) · Gemma weights under Google's terms · Apple Silicon · M3 Max 48 GB reference

## Why this exists

I wanted to know where a 4B model's memory actually goes on Apple Silicon, and whether most of it could live on the SSD without decode falling apart. Every decode token reads every weight once, so throughput is bounded by bytes-readable-per-second over bytes-per-token. That means the SSD's bandwidth, not the GPU's compute, sets the floor for a streamed model. That was the bet worth testing.

This package is the applied end of a larger research programme. The experiments, the locked predictions, and the failures live in this repo under [`research/`](research/), the full forensic log of everything this tool grew from. This package started as the shipped end of that memory-residency project: a residency sweep that found a usable 1.92 GB floor, an activation census that found free sparsity, a membrane router that died at its own gate, and a distillation run that bought an order of magnitude and then diverged. The sweep reported that floor as *resident weight bytes*. Turning it into a package meant sampling the number the OS actually enforces (`phys_footprint`, the Activity Monitor figure), and that number told a different story: between-token eviction bounded the resident set but never the peak. Fixing that is what this package is. The research narrative lives under [`research/`](research/); this repo carries its own forensic log in [RESEARCH.md](RESEARCH.md).

## Benchmark

Apple M3 Max, 48 GB. Gemma 3 4B QAT 4-bit, 34 layers, greedy decode over the 5-prompt corpus, 128 tokens each. Footprint is `phys_footprint` (the number Activity Monitor shows), sampled at 50 ms and reported as the peak. Streamed↔dense equivalence is bit-exact: max|Δlogit| = 0.0 across both streamed configurations, 5/5 byte-identical greedy generations. Reproduce with `gemma-streaming bench`.

Dense throughput is this package's harness on the current mlx (0.31.2) / mlx-lm (0.31.3); it reproduces at ~101 tok/s across a fresh run. The research programme measured 51.1 tok/s for the same model on this machine on 2026-07-02 under its own harness (which runs a background sampler thread and a pinned older mlx). The ~2× gap is not one we can attribute beyond harness and mlx-version differences; it is stated plainly rather than reconciled.

| config | footprint peak (GB) | decode (tok/s) | disk read (GB) | regime |
|---|---|---|---|---|
| dense (0 streamed) | 3.37 | 100.0 | 0.002 | warm |
| streamed, `--memory-budget 2G` (26 streamed) | 2.01 | 11.6 | 1.38 | warm |
| streamed, `--memory-budget 2G`, cold | pending | pending | pending | cold |

The cold row needs a dropped page cache, which needs `sudo`. Run it yourself:

```
gemma-streaming bench --memory-budget 2G --cold --out bench_cold_2g.json
# purge the page cache from another terminal when prompted: sudo purge
```

Two honesty notes on this table:

- **Warm is optimistic.** The streamed run reads 1.38 GB from the SSD counter,
  not the ~34 GB its 26 streamed layers would move if every token hit the
  device. macOS serves most streamed reads from the unified buffer cache. On an
  idle machine that cache is the steady state; under memory pressure it is the
  first thing evicted, so the warm decode rate is a ceiling, not a floor. The
  cold row is the honest number, and it is the one still pending.
- **Peak is not at-rest.** The model loads dense before the first layer is
  evicted, so the load-time transient exceeds steady-state decode. The 2.01 GB
  peak above is measured across decode; the budget bounds the decoding
  footprint, not the moment of loading.

## Quickstart

```
uv tool install gemma-streaming
gemma-streaming setup
gemma-streaming generate "Explain the Big Bang briefly." --memory-budget 2G
```

`setup` resolves `mlx-community/gemma-3-4b-it-qat-4bit` and repacks it into
per-layer shards. `generate` plans which layers stay resident to fit the budget
and streams the rest from disk, one layer at a time. No weights are bundled; you
download them once, locally.

## `chat`: multi-turn REPL

```
gemma-streaming chat --memory-budget 2G --surgery ranked:8
```

An interactive session that keeps one KV cache across turns, so each turn feeds
only the tokens the cache has not seen rather than re-prefilling the whole
conversation. On the real Gemma template a second turn fed 13 tokens against a
28-token full re-template; forcing a diverged prefix falls back to a full
re-prefill that byte-matches the cached path at temperature 0. Commands:

| command | effect |
|---|---|
| `/exit` | end the session |
| `/reset` | clear history and start a fresh cache |
| `/stats` | print footprint, tok/s, cache size, and turn count |
| `/save <file>` | write the transcript to a file (refuses to overwrite) |

`/stats` reports the cache size in tokens and the current and peak footprint.

## `--surgery`: exact activation sparsity, no training

Gemma's MLP gate runs 70–90% negative on most tokens, so its GeGLU has been
computing near-zero contributions for most neurons all along. Swap `gelu` for
`relu` inside a few gates and those near-zeros become exact zeros: free
structured sparsity, no fine-tuning, no weight edits beyond the activation
function.

```
gemma-streaming generate "..." --memory-budget 2G --surgery ranked:8
```

`ranked:8` operates the set `[1, 2, 3, 4, 5, 6, 23, 33]`, the eight most
gate-negative layers by a census on the unmodified model, selected in
amenability order `2, 3, 1, 6, 5, 4, 23, 33` (most gate-negative first) and
applied as the sorted set (`data/surgery_layers.json`). A preregistered gate compared that set against
eight evenly-spaced layers, with the predictions locked before any measurement;
ranked won on every axis, and the preregistered risk that clustering the swap on
early layers would compound damage did not materialise (`GATE_VERDICT:
RANKED_WINS`). Measured against the unmodified model:

| set | exact zeros in operated gates | KL vs original | wikitext NLL | held-out NLL |
|---|---|---|---|---|
| `ranked:8` | 91.6% | 0.166 | +3.5% | −6.9% |
| `even:8` | 79.6% | 0.250 | +9.2% | +4.9% |

Ranked wins on every axis: choosing the amenable layers, not evenly-spaced
ones, is most of the quality. Two rules the measurements enforce:

- **K ≤ 8.** Operating evenly-spaced layers, the held-out NLL delta walks −2.2%
  at 4, −3.2% at 8, +11.9% at 16, +36.6% at 24, +98.4% at all 34. The crossover
  sits between 8 and 16: the free-lunch regime is local, and beyond it the
  per-layer errors compound through the residual stream instead of staying
  additive. `ranked:8` is the supported ceiling.
- **Sparsity here is a memory/architecture result: it does not make decode
  faster.** The zeros are real, but the matmul still dispatches the full kernel;
  isolated sparse-matmul dispatch bottoms out at a ~185–201 µs floor per call
  that no zero fraction reduces. Surgery buys exactness and a smaller effective
  weight, not throughput.

## `--speculative`: fewer streamed passes per token

```
gemma-streaming generate "..." --memory-budget 2G --speculative mlx-community/gemma-3-1b-it-qat-4bit
```

A small resident draft proposes tokens; the streamed target verifies k+1
positions in a single forward. Each streamed layer loads once per forward
regardless of how many positions that forward carries, so the streamed
bytes-per-token is divided by the mean accepted draft length. That is the lever:
streaming cost is dominated by bytes read per token, and verifying several
tokens per sweep reads each layer once for all of them.

Measured with `gemma-streaming bench --memory-budget 2G --speculative
mlx-community/gemma-3-1b-it-qat-4bit --num-draft 4`, same machine and corpus as
the table above, against the greedy warm 2G run:

| config | decode (tok/s) | footprint peak (GB) |
|---|---|---|
| streamed 2G, greedy | 11.6 | 2.01 |
| streamed 2G, `--speculative` gemma-3-1b, `--num-draft 4` | 34.1 | 3.33 |

Decode is 2.96× faster: the target verifies several positions per streamed
sweep, so it makes fewer sweeps per output token. Streamed bytes moved per sweep
are constant, so streamed bytes-per-token falls by the sweep-reduction factor,
and the 2.96× throughput gain is a conservative floor on it: draft compute
eats into throughput but not into the sweep count, so the true bytes-per-token
reduction is at least this large. The draft is resident (~1.3 GB), which is why
peak exceeds the 2 GB budget here: the budget bounds the streamed target, not
the added draft.

One honesty note, the same one the main table carries: the raw SSD byte counter
(`disk_read_bytes`) does not show this on an idle machine. The page cache holds
the streamed shards, so warm runs (greedy and speculative alike) report
near-zero disk bytes, and the reduction lives in the sweep count that throughput
measures, not in the counter. The raw per-token SSD saving surfaces only in the
cold / memory-pressured regime.

## How it works

- **Lazy handles.** Each streamed layer's weights are an `mx.load` handle, not
  resident arrays; the bytes materialise only when the layer's forward runs.
- **Per-layer eviction.** A streamed layer's forward ends at an eval boundary on
  its output and KV-cache update, then re-installs a fresh lazy handle, dropping
  that layer's weights before the next one loads. Decode peak is bounded by the
  resident set plus one streamed layer. This is the whole reason the budget flag
  means anything: the earlier between-token design evicted too late and bounded
  nothing.
- **Page-cache honesty.** `phys_footprint` is the Activity Monitor number, which
  USS/RSS understate for Metal buffers; warm decode rates ride the page cache
  and are optimistic under memory pressure. The `--cold` regime is the real
  test.

## Principles I will not bend on

1. **Bit-exact, or it is a regression.** Streaming and evicting layers must
   produce the dense model's logits, not merely close ones. Verified at
   max|Δlogit| = 0.0 and 5/5 byte-identical greedy generations. Surgery is the
   only lossy path here, and it is opt-in and labelled as such.
2. **Peak means `phys_footprint`, not RSS.** USS and RSS undercount Metal buffer
   allocations, which is exactly how a design that bounded the resident set
   looked fine while the true peak sat at 3.25 GB. The budget is enforced against
   the number the OS charges you.
3. **Warm is a ceiling; cold is the truth.** Every warm number rides the macOS
   page cache and is an optimistic bound. The cold sweep needs `sudo purge` and
   therefore a human, so it is still pending, said plainly, not rounded away.
4. **Sparsity is a memory result, not a speed one.** The zeros surgery produces
   are real and they shrink the effective weight, but the kernel still
   dispatches in full. I will not sell it as throughput.
5. **The log spends more words on failures than wins.** [RESEARCH.md](RESEARCH.md)
   records the eviction that did not bound the peak, the metric that lied, and
   the counters that read zero, because the next person's time is worth more than
   this repo's polish.

## Known limitations

- **The cold sweep is unrun.** Every streamed throughput figure is warm-cache
  and optimistic. The cold regime is shipped (`--cold`) but the row is `pending`
  until someone with `sudo` runs it.
- **Speculative decode exceeds the budget.** The 1B draft is resident (~1.3 GB),
  so the speculative peak is 3.33 GB. The budget bounds the streamed target, not
  the added draft.
- **Surgery stops at K = 8.** Beyond eight operated layers quality collapses as
  per-layer errors compound through the residual stream (crossover between 8 and
  16). `ranked:8` is the supported ceiling; larger K is not offered as a default.
- **The dense-throughput gap is unreconciled.** This harness measures dense at
  ~100 tok/s; the research programme measured 51.1 tok/s for the same model on this
  machine under a different harness and mlx version. The ~2× gap is attributed to
  harness and mlx-version drift and left unreconciled rather than papered over.

## Roadmap

- v0.2: gemma-streaming serve, an OpenAI-compatible HTTP+SSE streaming server (the qwen3-mlx interface, on the memory axis).

## Model & licence

Code is Apache-2.0 (`LICENSE`). No model weights are redistributed; `setup`
downloads `mlx-community/gemma-3-4b-it-qat-4bit` to your machine. Gemma weights
are governed by Google's [Gemma Terms of
Use](https://ai.google.dev/gemma/terms) and the [Gemma Prohibited Use
Policy](https://ai.google.dev/gemma/prohibited_use_policy); your use of the
weights is subject to both.

## How this was built

The redirect at the top is the payoff: the number that mattered was never the
2 GB, it was learning which eviction bounds the peak and which only looks like it
does. This repo's own forensic log is [RESEARCH.md](RESEARCH.md): the gate, the
discovery, and the independent verification, with the numbers that decided each.
The condensed arc for this package is in [`docs/WRITEUP.md`](docs/WRITEUP.md).

The full research programme that produced this package lives in this repo under
[`research/`](research/). [RESEARCH.md](RESEARCH.md) at the root is this
package's own build log; [`research/`](research/) holds the five-experiment
programme behind it: [`research/RESEARCH.md`](research/RESEARCH.md) is the
append-only forensic log, [`research/REPORT.md`](research/REPORT.md) is the
synthesis, and [`research/predictions/`](research/predictions/) holds the
predictions that were integrity-locked with SHA-256 sidecars before any
measurement was taken, with [`research/verify.sh`](research/verify.sh) to
re-check them. The wider record there covers a residency sweep that found the
1.92 GB floor, an activation census that found the free sparsity, a membrane
router that died at its own gate, and a distillation run that bought an order of
magnitude and then diverged. See also [`CHANGELOG.md`](CHANGELOG.md) for the
release notes.
