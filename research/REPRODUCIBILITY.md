# Reproduction checklist

Use the PowerShell commands in README from the fork root. Original code had no dependency manifest. requirements.txt records the tested Python 3.12.10 environment including torch 2.7.1+cpu, torchvision 0.22.1+cpu, NumPy 2.6.0, Matplotlib 3.11.2 and Pillow 13.0.0. pip check passed. Windows 11 Home Single Language, Ryzen AI 9 HX 370, Radeon 890M, about 31.1 GiB visible RAM (8.9 free at inspection), 441 GiB free on D. No CUDA here. Cached alexnet-owt-7be5be79.pth corresponds to torchvision AlexNet ImageNet1K V1. To provision separately use torchvision.models.AlexNet_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True) after authorizing the download. No download during experiments.

## Car data contract

See original README links for SA-Car-2, SP-Car-2 and real Car Accidents. Verify the synthetic variant with authors before acquiring. Set SYNARA_DATA to a root with sd2_datasets/car_accidents/<class>/<file>, car_accidents/train/<class>/<file>, car_accidents/test/<class>/<file> and usability_scores/scores_car_accidents. Supply two matching class directories in each split. Request the trusted combined pickle from the authors with one entry per synthetic path pointing to the 11 metric names in BASELINE_AUDIT.md. The local adapter maps final class/file pairs. Check distinct train/test identities and scoring provenance. Keep a versioned manifest with image and score hashes outside Git and pass its identifier as --data-version. No actual corpus version established here.

Score reconstruction would need a separate audited environment for historical torchmetrics image metrics, scikit-learn and local paths. Inspect metrics_calculations/R01_UsabilityScore.py and B01_compine_all_metrics.py before attempting it. The root A01 sweep imports legacy utilities. Use experiment.py for the controlled subset.

## Evidence

Each UUID folder contains meta.json and epochs.jsonl. Preserve the original folder for failed jobs. Record hard kills externally and exclude running jobs. In a fresh directory repeat with the same seed. No exact state restoration. Archive lines are JSON pairs of metadata and epoch arrays compressed with gzip. Timing includes Git lookup and logging, excludes Python startup. Training loss is the mean of batch means and validation loss is example weighted. Patience is logged after any reset.

Run analysis on one completed matched cohort per tier. Keep different code commits, hardware, versions and repeated trials separate. For a combined report place the relevant UUID directories directly under one analysis root. Generated files are local, results.tex includes only the selected cohorts. Store summaries before changing input. Wall times and run IDs vary. The archived SD 4 command predates the output directory flag and used runs directly.
