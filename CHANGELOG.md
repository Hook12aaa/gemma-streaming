# Changelog

## 0.1.0 (2026-07-04)

First release. Run Gemma 3 4B under a memory budget on Apple Silicon by
streaming layers from SSD.

- `gemma-streaming setup`: resolve `mlx-community/gemma-3-4b-it-qat-4bit` and
  repack it into per-layer shards. No weights are redistributed.
- `gemma-streaming generate --memory-budget 2G`: plan the resident set to fit a
  budget and stream the rest. Per-layer eviction bounds decode footprint to the
  resident set plus one streamed layer; outputs are bit-identical to dense.
- `--surgery ranked:K` swaps GeGLU for ReGLU on the K most gate-negative layers
  for exact activation sparsity with no training. `ranked:8` measures 91.6%
  exact zeros at KL 0.166; K ≤ 8 (quality collapses beyond, crossover 8–16).
- `--speculative <draft>`: a resident draft verifies k+1 positions per streamed
  forward, dividing streamed disk-bytes-per-token by the mean accepted length.
- `gemma-streaming chat`: multi-turn REPL that keeps one KV cache across turns,
  feeding only the tokens the cache has not seen; `/exit`, `/reset`, `/stats`,
  and `/save`. Diverged template prefixes fall back to a full re-prefill.
- `gemma-streaming bench [--cold]`: reproducible greedy benchmark over the
  5-prompt corpus; reports `phys_footprint` peak, decode tok/s, and the SSD
  read-bytes counter, labeled warm or cold.
- Real-model integration suite covering identity, budget, speculative, surgery,
  and bench.
