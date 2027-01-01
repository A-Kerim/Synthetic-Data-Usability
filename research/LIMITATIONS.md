# Threats to validity

The precise paper revision, original data, score provenance, software versions and training seeds remain unresolved. Verify whether scoring used validation images, and exclude any test leakage. Ranking by descending FID deserves inspection. A score pickle can execute code. Use only trusted files.

All arms share a classifier. Validation is reused for adaptation and checkpoint selection. Integer feedback, epsilon shrinkage, dropout mode, overlap and a short decision horizon can obscure or exaggerate differences. Gamma changes effective exploration as well as mean weighting. One reversal is exogenous and symmetric. Seed uncertainty is conditional on the same data. No generalization from fixtures to real training.

Only the CPU runner and simulation were exercised. GPU determinism, original score generation scripts and the historical all-model sweep remain unverified. No exact resume or external experiment tracking. Major version changes can alter transforms or weights.
