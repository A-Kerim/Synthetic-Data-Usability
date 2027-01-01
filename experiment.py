"""Run from the repository root."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import time
import uuid

import numpy as np
import torch
import train


def simulate(selector, seed, epochs, noise, log):
    rng = np.random.default_rng(seed)
    for t in range(epochs):
        means = [70, 65] if t < epochs // 2 else [65, 70]
        rewards = np.clip(np.rint(rng.normal(means, noise)), 0, 100)
        arm = int(selector.select_loader())
        selector.update_rewards(arm, rewards[arm])
        log(dict(epoch=t+1, arm=arm, optimal=int(arm == np.argmax(means)),
                 reward=float(rewards[arm]), **train.statistics(selector)))


def run(config, root=Path("runs")):
    selector = train.make_selector(2, config["method"], config["gamma"])
    seed = config["seed"]
    name = uuid.uuid4().hex
    folder = root / name
    folder.mkdir(parents=True)
    print(folder)
    start = time.perf_counter()
    meta = dict(config, run=name, commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(), status="running",
        torch=torch.__version__, numpy=np.__version__, beta=2)

    def save():
        temp = folder / "meta.tmp"
        temp.write_text(json.dumps(meta, indent=2))
        temp.replace(folder / "meta.json")

    save()
    try:
        with (folder / "epochs.jsonl").open("x") as stream:
            def log(row):
                row["seconds"] = time.perf_counter() - start
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)

            if config["tier"] == "simulation":
                simulate(selector, seed, config["epochs"], config["noise"], log)
            else:
                meta.update(dataset="car_accidents", model="AlexNet", batch=8,
                            patience=3, lr=.01, momentum=.9, pretrained=True,
                            device="cuda" if torch.cuda.is_available() else "cpu")
                save()
                if not (Path(os.environ["SYNARA_DATA"]) / "usability_scores/scores_car_accidents").is_file():
                    raise FileNotFoundError("Missing Car scores")
                weights = Path(torch.hub.get_dir()) / "checkpoints/alexnet-owt-7be5be79.pth"
                if not weights.exists():
                    raise FileNotFoundError(weights)
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                torch.use_deterministic_algorithms(True)
                _, best, acc, loader, _, _ = train.train(
                    config["epochs"], "car_accidents", "Ours", 0, 5, False, "", 1., True,
                    bandit_strategy=config["method"], discount_factor=config["gamma"], log=log)
                meta["best_validation"] = acc
                if config["tier"] == "final":
                    import test
                    meta["test"] = test.test("", best, loader, "car_accidents")[2]
        meta["status"] = "complete"
    except BaseException as error:
        meta.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                    error=type(error).__name__)
        raise
    finally:
        meta["seconds"] = time.perf_counter() - start
        save()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tier", choices=["simulation", "pilot", "final"])
    parser.add_argument("--bandit-strategy", dest="method", default="ucb")
    parser.add_argument("--discount-factor", dest="gamma", type=float, default=1.)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--noise", type=float, default=4.)
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--data-version")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    sim = args.tier == "simulation"
    epochs = args.epochs if args.epochs is not None else (100 if sim else 20)
    if epochs < (2 if sim else 1) or not 0 <= args.noise < np.inf:
        parser.error("Invalid epochs or noise")
    if not sim and (not args.data_version or not os.getenv("SYNARA_DATA")):
        parser.error("Set SYNARA_DATA and supply --data-version")
    if args.grid and (not sim or args.method != "ucb" or args.gamma != 1):
        parser.error("--grid is a standalone simulation option")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < 2**32 for s in args.seeds):
        parser.error("Use distinct uint32 seeds")
    if subprocess.check_output(["git", "status", "--porcelain", "--", "*.py", "requirements.txt"]):
        parser.error("Commit source changes before running")
    methods = [("ucb", 1.)] + [("discounted_ucb", g) for g in (.8,.9,.95,.99,1.)]
    for seed in args.seeds:
        for method, gamma in methods if args.grid else [(args.method, args.gamma)]:
            run(dict(tier=args.tier, seed=seed, epochs=epochs, method=method, gamma=gamma,
                     noise=args.noise if sim else None, data_version=args.data_version), args.output)


if __name__ == "__main__":
    main()
