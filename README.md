# Temporally Adaptive Synthetic Data Selection with Discounted UCB

Bùi Anh Minh · UROP · supervised by Dr. Leandro Soriano Marcolino

This research branch extends [Kerim et al.'s SYNARA code](https://github.com/A-Kerim/Synthetic-Data-Usability) at 7ab419a. Does giving recent real validation feedback more weight improve the final classifier? How quickly does selection respond and how often does it switch? My contribution integrates and evaluates an established discounted estimator in the released epoch loop. Each epoch decays all counts and sums before adding the selected arm's observed accuracy. Both methods retain beta 2 and the original patience diagnostic. See [audit](research/BASELINE_AUDIT.md) for material differences from Algorithm 2 and [method](research/METHODOLOGY.md) for equations.

**Status** · Six automated checks including a cached AlexNet fixture and 360 two-arm simulations completed. No real image reproduction or held-out result yet. See [experiment log](research/EXPERIMENT_LOG.md), [limitations](research/LIMITATIONS.md) and [literature](research/LITERATURE_REVIEW.md).

## Install and verify

PowerShell, Python 3.12, from this branch's root. Use a clean source tree for logged runs.

~~~powershell
python -m venv .venv
$p = ".\.venv\Scripts\python.exe"
& $p -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
& $p -m pip check
& $p -m unittest discover -s tests
# Optional sixth check with cached AlexNet weights
$env:ALEXNET_SMOKE = "1"
& $p -m unittest discover -s tests
~~~

## Reproduce simulation and report

~~~powershell
& $p analyse.py research/simulation.jsonl.gz research/noise.jsonl.gz
Push-Location report
xelatex main
bibtex main
xelatex main
xelatex main
Pop-Location
~~~

To regenerate traces, use empty output directories each time.

~~~powershell
foreach ($sd in 0,4,8) {
    & $p experiment.py simulation --grid --noise $sd --seeds (1..20) --output "runs/repeat-$sd"
}
& $p analyse.py runs/repeat-4 runs/repeat-0 runs/repeat-8
~~~

## Image comparison after data and compute approval

Prepare the trusted Car corpus, weights and manifest per [reproduction checklist](research/REPRODUCIBILITY.md). Replace example paths and version. The runner executes the released mode 5 Ours configuration on Car AlexNet. The upstream sweep is retained for reference.

~~~powershell
$env:SYNARA_DATA = "D:\data"
$version = "REPLACE_WITH_MANIFEST_ID"
& $p experiment.py pilot --data-version $version --bandit-strategy ucb --seeds 42 --output runs/pilot
foreach ($g in 1.0,0.90,0.95) {
    & $p experiment.py pilot --data-version $version --bandit-strategy discounted_ucb --discount-factor $g --seeds 42 --output runs/pilot
}
& $p analyse.py runs/pilot
~~~

After protocol agreement and validation selection only, set $gamma to the frozen numeric value and run both commands.

~~~powershell
& $p experiment.py final --data-version $version --seeds (101..110) --output runs/final
& $p experiment.py final --data-version $version --bandit-strategy discounted_ucb --discount-factor $gamma --seeds (101..110) --output runs/final
& $p analyse.py runs/final
~~~

## Repository guide

* train.py and dataset.py contain the selector, shared loop and loader adapter. models.py and test.py retain upstream architecture and evaluation.
* experiment.py writes raw UUID runs. analyse.py produces CSV, numbered LaTeX tables and PDF/350 dpi PNG plots under report/generated. Recompile report/main.tex after analysis.
* [Research plan](research/RESEARCH_PLAN.md), [protocol](research/EXPERIMENT_PROTOCOL.md), [learning guide](research/LEARNING_GUIDE.md) and [claim ledger](research/REPORT_EVIDENCE_MAP.md) connect decisions to evidence.
* [Report instructions](report/README.md) include Overleaf setup. See [Kerim et al.](https://arxiv.org/abs/2412.05466) and [Garivier and Moulines](https://arxiv.org/abs/0805.3415).

---

## Original authors' README and licence


# Multi-Armed Bandit Approach for Optimizing Training on Synthetic Data


<img src='https://github.com/A-Kerim/Synthetic-Data-Usability-2024/blob/0584347267c14c7686efb7c7ca2d1dcfa964581b/our-metric.png'>
Each synthetic image, Ii, is assigned a usability score U, which is derived from pixel-level and high-level information.

## Abstract
Supervised machine learning methods require large-scale training datasets to perform well in practice. Synthetic data has been showing great progress recently and has been used as a complement to real data. However, there is still a great urge to assess the usability of synthetically generated data. To this end, we propose a novel _UCB_-based training procedure combined with a dynamic usability metric. Our proposed metric integrates low-level and high-level information from synthetic images and their corresponding real and synthetic datasets, surpassing existing traditional metrics. Utilizing a _UCB_-based dynamic approach ensures continual enhancement of model learning. Unlike other approaches, our method effectively adapts to changes in the machine learning model's state and considers the evolving utility of training samples during the training process. We show that our metric is a simple yet effective way to rank synthetic images based on their usability. Furthermore, we propose a new pipeline for generating synthetic data by integrating a Large Language Model with Stable Diffusion. Our quantitative results show that we are able to boost the performance of a wide range of supervised classifiers by deploying our approach. Notably, we observed an improvement of up to 10% in classification accuracy compared to traditional metrics, demonstrating the effectiveness of our approach.

## Synthetic Datasets
* **SA-Car-2**, **SA-CIFAR-10**, and **SA-Birds-525** datasets can be downloaded from the following [link](https://drive.google.com/file/d/16Tg9rOYYaChRTpwNj44c4skPE5We9PaX/view?usp=drive_link).
* **SP-Car-2**, **SP-CIFAR-10**, and **SP-Birds-525** datasets can be downloaded from the following [link](https://drive.google.com/file/d/1c1PuSFV3iZ0vpoqHBaoDOves1sdCIyTk/view?usp=drive_link).

## Real Datasets
* The **Car Accidents** dataset can be downloaded from the following [link](https://drive.google.com/file/d/1f1vYYQ0duM50MouKghRr-dejeVZT4Hd8/view?usp=drive_link).
* The **CIFAR-10** dataset can be downloaded from the following [link](https://www.cs.toronto.edu/~kriz/cifar.html).
* The **Birds** dataset can be downloaded from the following [link](https://drive.google.com/file/d/1NvVfcrvXNOzX8mz1A-yhudegYJZXprSJ/view?usp=drive_link).
  
## Contact Authors
* Abdulrahman Kerim, PostDoc at Surrey University, a.kerim@surrey.ac.uk
* Leandro Soriano Marcolino, Lecturer at Lancaster University, l.marcolino@lancaster.ac.uk

## Licence
* The dataset and the framework are made freely available to academic and non-commercial purposes. They are provided “AS IS” without any warranty.   
* If you use the dataset or the framework feel free to cite our work (paper link will be shared in the future).

## Acknowledgements
Abdulrahman Kerim was supported by the Faculty of Science and Technology - Lancaster University.
