# Claim ledger

|Claim|Input and code|Analysis and report output|Boundary|
|---|---|---|---|
|Epoch selection differs from paper|7ab419a train.py 403–473, preprint Algorithm 2|BASELINE_AUDIT.md, analyse.py workflow.pdf|Exact edition pending|
|Exponential decay and gamma one|train.py statistics and DiscountedUCB, tests/test_research.py|analyse.py decay.pdf and trace assertions|Ordered initialization|
|Adaptation and switching|experiment.py simulate, research/simulation.jsonl.gz, per-run simulation.csv|analyse.py simulation.tex, simulationcost.tex, simulationoptimal.pdf, simulationarm.pdf, simulationcount.pdf, simulationmean.pdf, simulationscore.pdf, simulationbonus.pdf|SD 4, exogenous reversal|
|Noise sensitivity|same archive plus research/noise.jsonl.gz|analyse.py sensitivity, noise.tex|Deterministic zero noise and one higher SD|
|Image learning dynamics pending|experiment.py pilot, runs/<id>/epochs.jsonl, train.train|analyse.py pilotvalidation.pdf, pilottrain_loss.pdf, pilotvalidation_loss.pdf, pilot.csv|Validation selection only|
|Final benefit pending|final runs/<id>/meta.json, test.test|analyse.py final.tex, finaltest.pdf, finalseconds.pdf, final.csv|Held-out paired seeds required|

All generated tables are in report/generated/tables and figures in report/generated/figures. Report numbering follows the active inputs.
