# Epoch clock and numerical convention

At epoch t choose from the previous state. Visit indices 0 through K−1 once, then prioritize the first effective count below 1e−12, otherwise take the first maximum. Train one shared model on the selected loader. Use r = floor(100 correct / total) on real validation. Apply once to every arm with I indicating selection

    N ← γN + I
    S ← γS + I r
    d = N + 0.00001
    score = S/d + 2 sqrt(log(max(1, sum N))/d)

N and S start at zero in float64. total_counts tracks epochs, independent of effective mass. Positive mass sums to (1−γ^t)/(1−γ), or t at one. The guard makes pre-observation diagnostics finite. Extreme decay can exhaust floating point precision. Priority handles vanishing counts, though very small factors can repeatedly prioritize low indices. Avoid these outside stress tests.

The theoretical weighted mean is S/N. Logged mean uses the released epsilon adjustment. At very low mass this shrinks it, so discounting also changes the bonus and regularization. Bonus and score are post-update diagnostics for the next decision. Only selected arms receive fresh feedback. A strict improvement saves the best model in memory. After three misses a diagnostic choice is printed and misses reset. Next epoch always recomputes selection.

Garivier and Moulines use discounted mass and a padding multiplier 2B sqrt(xi). We retain beta 2 on percentage feedback, without claiming their tuning or guarantees. Gamma one reproduces released operations for the normal ordered loop. The separate test uses the validation-best checkpoint once.
