# Reading notes

1. [Kerim, Marcolino, Nascimento and Jiang, 2024](https://arxiv.org/abs/2412.05466), §§3.3–3.4 and Algorithm 2. Synthetic image quality and class cohesion induce different rankings. UCB balances observed validation accuracy and exploration. Comparing with static rankings alone would not answer whether older feedback deserves less weight. The title differs from the supplied SYNARA title.
2. [Garivier and Moulines, 2008 preprint](https://arxiv.org/abs/0805.3415), discounted empirical average and padding equations. Discounting reduces historical mass even for unplayed arms. Their non-stationary reward setting motivates the estimator. Shared classifier state, correlated validation observations and single final model selection limit transfer of theoretical conclusions.

The research gap tested here is incremental value within the released adaptive training loop. No priority or invention claim.
