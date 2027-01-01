# Does discounting improve SYNARA selection and downstream classification?

As a shared classifier changes, early validation measurements may lose relevance. SYNARA already adapts. Bùi Anh Minh investigates the additional effect of temporal weighting on a single final model decision.

Primary null is zero paired difference in held-out accuracy of validation-selected checkpoints. Either sign is plausible. Faster forgetting may shorten post-change response time yet increase switching and seed variance. Test this secondary hypothesis using a paired reversal simulation, then measure arm frequencies, switches, effective counts and validation trajectories in training. Examine sensitivity to gamma and report negative outcomes. Model state confounds arm-level causal interpretations. No cumulative return endpoint.

Start with the released 11-arm 20-epoch design. Pilot Car AlexNet before locking gamma and paired seeds. Hold subsets and initialization fixed within pairs. Restrict claims to tested settings. See EXPERIMENT_PROTOCOL.md.
