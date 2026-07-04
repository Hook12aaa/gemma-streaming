# Surgery Predictions (locked before any training)

Basis: day-0 Measured values from `.residency/surgery/evals.jsonl` step 0
(quoted in RESEARCH.md) + the ReLUfication literature (Mirzadeh et al. 2023;
LLM-in-a-Flash Falcon fine-tune), which reports rapid sparsity emergence and
quality recovery when swapping to ReLU-family activations and fine-tuning.
Day-0 (step 0, NO training) measured: zero_frac_operated_mean=0.788 (per-layer
L4=0.897, L20=0.782, L12=0.748, L28=0.700), zero_frac_control_mean=0.0134 (a
bf16 gelu-saturation artifact, not a patch leak — see RESEARCH.md),
heldout_nll_delta_rel=+0.0069, kl_vs_original=0.0891,
concentration90_operated=0.844. The preregistered probe gate (>= 0.60 zeros AND
<= 2% NLL) is ALREADY met at day-0; adapter training is therefore expected to
refine, not rescue.

Amendment (2h run): the user approved a SHORTENED training run of ~2 hours
rather than the originally scoped multi-hour schedule. The predictions below
concern the trained trajectory over that ~2h run and its final (~2h)
checkpoint; ranges are stated with the shortened budget in mind (less time to
drift, so the day-0 structure is expected to be amplified rather than
overturned).

Tolerance for verdicts: measured within the stated range = PASS, adjacent
(within 1.5x of a bound) = INCONCLUSIVE, else FAIL.

<!-- integrity-block:start -->
P1 zero_frac_operated_mean does not DECREASE below 0.75 at any checkpoint
   (training must not undo the free sparsity; single-checkpoint dips <= 0.02
   allowed).
P2 zero_frac_operated_mean at the final (~2h) checkpoint: 0.80-0.90 (training
   amplifies sparsity as the model routes around dead units).
P3 heldout_nll_delta_rel at the final checkpoint: <= 0.0069 (training recovers
   quality relative to day-0; i.e., delta shrinks or holds).
P4 zero_frac_control_mean stays within 0.010-0.017 at every checkpoint (the
   bf16 saturation artifact is training-invariant; controls are frozen).
P5 kl_vs_original at the final checkpoint: 0.05-0.15 (adapters fit wikitext, so
   KL to the original will NOT shrink much and may grow slightly; quality is
   judged by NLL, not KL).
P6 The day-0 depth ordering (L4 > L20 > L12 > L28 by zero fraction) is
   PRESERVED at the final checkpoint (training amplifies rather than reshuffles
   the existing pattern).
<!-- integrity-block:end -->
