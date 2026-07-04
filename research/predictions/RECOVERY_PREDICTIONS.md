# Recovery Predictions (locked before any real training segment)

Basis: day-0 measured values for the fully-operated (all 34 layers) student —
`kl_vs_original`=5.01, gibberish generations, `mean_agreement`~0, and the
day-0 free sparsity that survives the full ReGLU swap. These predictions were
written knowing the day-0 numbers AND the D3 distillation smoke slope (loss
5.034 → ~1.24 over 20 real steps, noisy but descending), plus the
ReLUfication literature (Mirzadeh et al. 2023; LLM-in-a-Flash Falcon
fine-tune), the KL-distillation objective the recovery trainer optimizes, and
the 30-40h compute budget for the run.

Distinction from the surgery phase: surgery operated a SUBSET of layers and
was already near-recovered at day-0. Recovery operates ALL 34 layers, so
day-0 is genuinely broken (KL 5.01, gibberish) and the trajectory below
concerns climbing OUT of that hole via distillation, not refining an
already-good checkpoint.

Segment 1 = the first ~10h training segment; full budget = 30-40h across
segments.

Tolerance for verdicts: measured within the stated range = PASS, adjacent
(within 1.5x of a bound) = INCONCLUSIVE, else FAIL.

Text-wins rule: transcripts are the holistic ground truth. If the metric
gates (G1) fire but the generations remain visibly broken (gibberish, loops,
non-sequiturs on the suite prompts), the recovery is NOT accepted — the
transcripts override the metrics.

<!-- integrity-block:start -->
G1 (gate) FULL_RECOVERY iff any checkpoint: heldout_nll_delta_rel <= 0.05
   AND kl_vs_original <= 0.15 AND zero_frac_operated_mean >= 0.70,
   subject to the text-wins rule.
P1 Distillation loss falls monotonically (checkpoint-noise dips allowed)
   from its initial value (order 4-6 nats) throughout segment 1.
P2 kl_vs_original at the end of segment 1 (~10h): 0.5-2.0 (an order of
   magnitude below day-0's 5.01, one above the 0.15 gate).
P3 heldout_nll_delta_rel at end of segment 1: 0.05-0.40.
P4 zero_frac_operated_mean stays >= 0.70 at every checkpoint (distillation
   does not un-sparsify the gates).
P5 mean_agreement rises monotonically across segments from ~0 at day-0;
   end of segment 1: 0.10-0.60 (wide - no prior art at this scale).
P6 Full gates (G1) are NOT reached within segment 1 but ARE reached within
   the 30-40h budget IF the P2/P3 trajectory holds log-linearly.
<!-- integrity-block:end -->
