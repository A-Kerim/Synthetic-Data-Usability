# Decisions

* Use a separate clone to leave the source archive untouched. Compare against the code the reader can execute. A paper reconstruction would change the initial arm, available subsets and decision times simultaneously.
* Preserve percentage flooring, epsilon, eval-mode persistence and beta despite potential drawbacks. Altering these could mask the effect of time weighting. Remove obsolete scheduler verbose keyword for torch 2.7. No scheduler steps added.
* Keep data-root override opt-in. Local Windows loaders use zero workers to avoid spawning 16 processes. Both policies use this setting. Strictly match local class/file score keys and reject missing or nonfinite entries.
* Choose Car AlexNet as a small binary task with available weights. Use common random numbers for simulation and separate cohorts for noise variation. Log the selected arm before the effect of its feedback appears in next epoch's decision.
* Keep raw runs immutable by unique IDs. Save metadata atomically, flush each epoch. A hard kill can leave running status. Never resume from only a best model, which would lose optimizer, loader RNG, selector and patience state. Restart with a new ID.
