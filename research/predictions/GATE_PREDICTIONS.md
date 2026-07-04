# Gate: ranked-8 vs even-8 — predictions (locked before measurement)

Context: monotonicity.json gives even-8 NLL delta −3.2% (N=8, evenly spaced).
The revival census (measured under the all-34 degraded model) ranked layers
1,2,3,5,6 highest by ReLU zero-frac (0.93–0.96) vs the operated set's 0.71–0.90.

<!-- integrity-block:start -->
P1: The unmodified-model neg-frac ranking will broadly agree with the revival
ranking (≥6 of its top-8 layers are in the revival top-10). Confidence 0.7.
P2: ranked-8 beats even-8 on kl_vs_original (lower KL). Confidence 0.6 —
the top-ranked layers cluster early (1,2,3,5,6), and clustered damage may
compound worse through the residual stream than spaced damage; that is the
risk this gate exists to measure.
P3: Both configurations stay in the free regime: heldout_nll_delta_rel ≤ 0.05
for both. Confidence 0.85.

Verdict rule (preregistered): winner = lower kl_vs_original, tiebreak lower
heldout_nll_delta_rel. Winner becomes the gemma-streaming default surgery
set; loser stays available behind a flag. If ranked-8 loses, the package
ships even-8 as default with an honest note.
<!-- integrity-block:end -->
