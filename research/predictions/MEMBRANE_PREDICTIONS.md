# Membrane Predictions (locked before Phase E)

Model: trace-driven simulation over the census (window/LRU policy, residency
reset at each of the 25 prompt-segment boundaries) + serial throughput model
(nucleus at baseline effective bandwidth, gather_qmm cost curve, parallel pread
bandwidth). Quality proxy at prediction time: fraction of activation mass
dropped at tau (<= 0.05 stands in for the KL <= 0.05 headline until measured).
Tolerance bands as before: measured within +/-30% of predicted = PASS, same
order of magnitude = INCONCLUSIVE, else FAIL.

Fetch-bandwidth choice (amendment 2, conservative): the SSD fetch granularity is
a single projection block (one up-proj block, ~256 KiB / 327,680 B of 4-bit
payload), not a 4 MiB streaming chunk. The predictor therefore reads the best
queue-depth bandwidth from the measured `bench_pread.json` row whose chunk size
is nearest the per-block byte size — the `262144` (256 KiB) row — giving
**5.466 GB/s (qd16 @ 256 KiB)**. It deliberately does NOT use the global maximum
`12.876 GB/s (qd32 @ 4 MiB)`: crediting the fetch path with the 4 MiB figure
would understate `t_fetch` by ~2.4x and bias the gate toward GO. This experiment
leans conservative by design.

Verdict basis: the `1.3x` throughput margin over the layer-streaming target and
the `mass_dropped <= 0.05` quality proxy are preregistered and immovable.

<!-- integrity-block:start -->
budget_gb=1.9 tau=0 predicted_tps=4.48 fetched_mb_per_token=989.7 mass_dropped=0.0000 window=1 budget_blocks=13 resident_blocks_mean=13.0 t_nucleus=11.93ms t_sparse=30.41ms t_fetch=181.06ms gather_k=40 pread=262144B@5.466GBs
budget_gb=1.9 tau=0.808594 predicted_tps=5.39 fetched_mb_per_token=741.9 mass_dropped=0.1034 window=1 budget_blocks=13 resident_blocks_mean=13.0 t_nucleus=11.93ms t_sparse=37.92ms t_fetch=135.74ms gather_k=20 pread=262144B@5.466GBs
budget_gb=1.9 tau=1.17188 predicted_tps=7.60 fetched_mb_per_token=491.9 mass_dropped=0.2799 window=1 budget_blocks=13 resident_blocks_mean=13.0 t_nucleus=11.93ms t_sparse=29.70ms t_fetch=90.00ms gather_k=20 pread=262144B@5.466GBs
budget_gb=1.9 tau=1.71875 predicted_tps=11.12 fetched_mb_per_token=242.3 mass_dropped=0.5344 window=20 budget_blocks=13 resident_blocks_mean=12.9 t_nucleus=11.93ms t_sparse=33.62ms t_fetch=44.34ms gather_k=8 pread=262144B@5.466GBs
budget_gb=1.9 tau=2.46875 predicted_tps=17.30 fetched_mb_per_token=92.7 mass_dropped=0.7546 window=20 budget_blocks=13 resident_blocks_mean=12.9 t_nucleus=11.93ms t_sparse=28.91ms t_fetch=16.97ms gather_k=4 pread=262144B@5.466GBs
budget_gb=1.9 best_quality_ok_tps=4.48 target_layerstream_tps=15.71 ratio=0.28
budget_gb=1.7 tau=0 predicted_tps=4.45 fetched_mb_per_token=995.5 mass_dropped=0.0000 window=1 budget_blocks=5 resident_blocks_mean=5.0 t_nucleus=11.93ms t_sparse=30.41ms t_fetch=182.12ms gather_k=40 pread=262144B@5.466GBs
budget_gb=1.7 tau=0.808594 predicted_tps=5.36 fetched_mb_per_token=746.4 mass_dropped=0.1034 window=1 budget_blocks=5 resident_blocks_mean=5.0 t_nucleus=11.93ms t_sparse=37.92ms t_fetch=136.55ms gather_k=20 pread=262144B@5.466GBs
budget_gb=1.7 tau=1.17188 predicted_tps=7.55 fetched_mb_per_token=496.5 mass_dropped=0.2799 window=1 budget_blocks=5 resident_blocks_mean=5.0 t_nucleus=11.93ms t_sparse=29.70ms t_fetch=90.83ms gather_k=20 pread=262144B@5.466GBs
budget_gb=1.7 tau=1.71875 predicted_tps=11.04 fetched_mb_per_token=246.2 mass_dropped=0.5344 window=20 budget_blocks=5 resident_blocks_mean=5.0 t_nucleus=11.93ms t_sparse=33.62ms t_fetch=45.04ms gather_k=8 pread=262144B@5.466GBs
budget_gb=1.7 tau=2.46875 predicted_tps=17.13 fetched_mb_per_token=95.9 mass_dropped=0.7546 window=20 budget_blocks=5 resident_blocks_mean=5.0 t_nucleus=11.93ms t_sparse=28.91ms t_fetch=17.55ms gather_k=4 pread=262144B@5.466GBs
budget_gb=1.7 best_quality_ok_tps=4.45 target_layerstream_tps=11.86 ratio=0.38
NO_GO
<!-- integrity-block:end -->
