# Walkthrough for Minh

1. Read BASELINE_AUDIT.md alongside train.py at 7ab419a. Trace the assignment to loader_index and check where best_loader_index is used. Explain the discrepancy to your supervisor.
2. Trace dataset.train_syntheticAst_real and get_top_n_paths_per_class. Draw two overlapping sets of image IDs. An arm is a ranking-based loader. Its reward measures the shared classifier after one epoch.
3. Work through tests/test_research.py test_math. For gamma .5 and observations (0,10), (1,8), (0,5), arm zero has N=1.25, S=7.5. Its unregularized mean is 6. Arm one has N=.5 and S=4. Explain why its bonus rises relative to arm zero. Then repeat at one.
4. Read train.DiscountedUCB, statistics and train.train. Identify the warm-up counter versus effective mass. Explain why the score logged at epoch 12 does not select the loader for epoch 12.
5. Run experiment.simulate and inspect research/simulation.csv. Compare arm counts and switches for the same seed. Use analyse.analyse to trace a paired percentage-point difference. Explain why a fast response in this simulation does not prove better final accuracy.
6. Before a meeting, rehearse the primary endpoint, what stays controlled, the agreement needed on patience and how a negative result would change the conclusion.
