"""Summarize one matched cohort per tier."""
import csv
import gzip
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path("report/generated")
figures = out / "figures"
tables = out / "tables"
contents = []


def figure(name, caption):
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(figures / f"{name}.{ext}", dpi=350, bbox_inches="tight")
    plt.close()
    contents.append(r"\begin{figure}[htbp]\centering\includegraphics[width=.92\linewidth]"
                    + "{generated/figures/" + name + ".pdf}\\caption{" + caption + r"}\end{figure}")


def table(name, caption, header, rows):
    body = [" & ".join(row) + r" \\" for row in [header, *rows]]
    tex = [r"\begin{table}[htbp]\centering\small\caption{" + caption + "}",
           r"\begin{tabular}{l" + "r"*(len(header)-1) + r"}\hline", body[0], r"\hline",
           *body[1:], r"\hline\end{tabular}\end{table}"]
    (tables/f"{name}.tex").write_text("\n".join(tex))
    contents.append(r"\input{generated/tables/" + name + "}")


def read(root):
    if root.is_file():
        with gzip.open(root, "rt") as f:
            for line in f:
                yield json.loads(line)
    else:
        if not root.is_dir():
            raise FileNotFoundError(root)
        for path in sorted(root.glob("*/meta.json")):
            meta = json.loads(path.read_text())
            if meta["status"] == "complete":
                yield meta, list(map(json.loads, (path.parent/"epochs.jsonl").read_text().splitlines()))


def summary(x):
    return f"{np.mean(x):.2f}" + (r" $\pm$ " + f"{np.std(x, ddof=1):.2f}" if len(x)>1 else "")


def analyse(tier, runs):
    sim = tier == "simulation"
    groups = {}
    records = []
    for m, rows in runs:
        key = "UCB" if m["method"]=="ucb" else "D " + str(float(m["gamma"]))
        group = groups.setdefault(key, {})
        if m["seed"] in group or len(rows) != m["epochs"]:
            raise ValueError("Duplicate seed or incomplete trace")
        group[m["seed"]] = rows
        arms = np.array([r["arm"] for r in rows])
        record = dict(m, policy=key, switches=int(np.count_nonzero(np.diff(arms))))
        for arm in range(len(rows[0]["count"])):
            record[f"arm{arm}"] = int(sum(arms == arm))
        if sim:
            post = arms[len(rows)//2:]
            record.update(post=100*post.mean(), delay=int(next(
                (i for i in range(len(post)-2) if post[i:i+3].all()), len(post))))
        records.append(record)
    fields = ["commit","epochs","noise","data_version","device","torch","numpy","beta"]
    if len({tuple(m.get(k) for k in fields) for m in records}) != 1:
        raise ValueError("Separate different cohorts into different input directories")
    seeds = sorted(groups["UCB"])
    if any(sorted(g)!=seeds for g in groups.values()):
        raise ValueError("Incomplete pairs")
    keys = sorted(groups, key=lambda k:(k!="UCB", k))
    records.sort(key=lambda m:(m["policy"],m["seed"]))
    with (out/f"{tier}.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    metric = {"simulation":"post","pilot":"best_validation","final":"test"}[tier]
    def values(k, field):
        return np.array([m[field] for m in records if m["policy"]==k])
    def traces(k, field):
        return np.array([[row[field] for row in groups[k][s]] for s in seeds])
    if "D 1.0" in keys:
        for field in ("arm","count","feedback","score","reward" if sim else "validation"):
            np.testing.assert_array_equal(traces("UCB",field), traces("D 1.0",field))
        np.testing.assert_array_equal(values("UCB",metric), values("D 1.0",metric))
    config = records[0]
    setup = f'{len(seeds)} paired seeds, {config["epochs"]} epochs'
    setup += f', noise SD {config["noise"]}' if sim else ', Car AlexNet, batch 8'
    target = {"simulation":"post-change optimal selections","pilot":"best validation accuracy",
              "final":"held-out accuracy"}[tier]
    results, costs = [], []
    for k in keys:
        y = values(k,metric)
        diff = y-values("UCB",metric)
        interval = "--"
        if len(seeds)>=10:
            boot = np.random.default_rng(42).choice(diff, (10000,len(diff))).mean(1)
            interval = "[%.2f, %.2f]" % tuple(np.percentile(boot,[2.5,97.5]))
        results.append([k, summary(y), f"{diff.mean():+.2f}", interval])
        costs.append([k, summary(values(k,"switches")), summary(values(k,"delay")) if sim else "--",
                      summary(1000*values(k,"seconds"))])
    table(tier, f"{tier.title()} {target} ({setup}). Mean and sample SD where available. "
          r"Paired differences in percentage points with percentile bootstrap 95\% intervals for at least ten pairs.",
          ["Policy", r"Rate (\%)", "Difference", "Interval"], results)
    table(tier+"cost", tier.title()+" switching and elapsed time including logging. "
          "Simulation delay counts epochs before three consecutive optimal choices, capped at the remaining horizon.",
          ["Policy","Switches","Delay","Time (ms)"], costs)
    x = np.arange(1,config["epochs"]+1)
    for field, label in ([("optimal","Seeds choosing optimal arm (%)")] if sim else
                         [("validation","Validation accuracy (%)"),("train_loss","Training cross entropy"),
                          ("validation_loss","Validation cross entropy")]):
        plt.figure(figsize=(7,3.2))
        for k in keys:
            plt.plot(x,traces(k,field).mean(0)*(100 if sim else 1), label=k, alpha=.8)
        if sim:
            plt.axvline(len(x)//2+.5, color="black",ls=":")
        plt.xlabel("Epoch")
        plt.ylabel(label)
        plt.legend(ncol=3, fontsize=8)
        figure(tier+field, tier.title()+" mean across seeds. D denotes discounted UCB with the indicated factor.")
    for field in ("arm","count","mean","score","bonus"):
        fig, axes = plt.subplots(len(keys),1,figsize=(7,1.25*len(keys)+.6),squeeze=False,sharex=True)
        for ax,k in zip(axes[:,0],keys):
            series = traces(k,field)[0]
            if series.ndim == 2:
                ax.set_prop_cycle(color=plt.get_cmap("tab20")(np.arange(series.shape[1])))
            lines = ax.plot(x,series,lw=1.1,drawstyle="steps-post")
            if k == keys[-1] and series.ndim == 2:
                ax.legend(lines, list(map(str,range(len(lines)))), ncol=len(lines),
                          loc="upper center", bbox_to_anchor=(.5,-.65), fontsize=7)
            ax.set_ylabel(k,rotation=0,labelpad=24)
        ax.set_xlabel("Epoch")
        axes[0,0].set_title("Selected arm" if field=="arm" else f"Post-update {field} by arm")
        figure(tier+field, f"{tier.title()} {field}, seed {seeds[0]}. "
               "Arm IDs start at zero. Curves follow loader order. Scores during initialization are diagnostic.")
    for field in (metric,"seconds"):
        plt.figure(figsize=(7,3))
        for k in keys:
            y = values(k,field)
            plt.scatter([k]*len(y),y,alpha=.3)
            plt.scatter(k,y.mean(),color="black",marker="_",s=180)
        plt.ylabel("Elapsed seconds" if field=="seconds" else target.capitalize()+" (%)")
        figure(tier+field, tier.title()+" individual seeds and means (black bars).")


def sensitivity(data):
    groups = {}
    for m, rows in data:
        if m["tier"] != "simulation" or len(rows) != 100:
            raise ValueError("Expected 100-epoch simulation")
        key = "UCB" if m["method"] == "ucb" else "D " + str(float(m["gamma"]))
        group = groups.setdefault((m["noise"], key), {})
        if m["seed"] in group:
            raise ValueError("Duplicate simulation")
        group[m["seed"]] = 100*np.mean([r["optimal"] for r in rows[50:]])
    results = []
    for k in ["UCB","D 0.8","D 0.9","D 0.95","D 0.99","D 1.0"]:
        row = [k]
        for sd in (0,4,8):
            values = groups[sd,k]
            if set(values) != set(range(1,21)) or groups[sd,"UCB"] != groups[sd,"D 1.0"]:
                raise ValueError("Check seed pairs and equivalence")
            row.append(summary(list(values.values())))
        results.append(row)
    table("noise", r"Post-change optimal choices (\%) by Gaussian noise SD, seeds 1 to 20. "
          "Zero noise repeats a deterministic trace.", ["Policy","SD 0","SD 4","SD 8"],results)


def main(root, extra=()):
    for path in (figures,tables):
        path.mkdir(parents=True, exist_ok=True)
    data = list(read(root))
    if not data:
        raise ValueError("No completed runs")
    plt.figure(figsize=(8,2))
    for y,method,step in [(.75,"UCB","Retain history"),(.25,"D-UCB","Decay all arms")]:
        for i,t in enumerate([method,"Select","Train","Validate",step,"Add feedback"]):
            plt.text(i,y,t,ha="center",va="center",fontsize=9,color="#134867")
            if i<5:
                plt.annotate("",(i+.62,y),(i+.38,y),arrowprops=dict(arrowstyle="->"))
    plt.xlim(-.45,5.6)
    plt.axis("off")
    figure("workflow","Released epoch loop. Updated statistics inform the next decision.")
    plt.figure(figsize=(6,3))
    for g in (.8,.9,.95,.99,1.):
        plt.plot(g**np.arange(51),label=g)
    plt.legend()
    plt.xlabel("Age (epochs)")
    plt.ylabel("Feedback weight")
    figure("decay","Weight of a past observation by discount factor.")
    for tier in ("simulation","pilot","final"):
        runs = [(m,r) for m,r in data if m["tier"]==tier]
        if runs:
            analyse(tier,runs)
        else:
            contents.append(tier.title()+" results pending.\\par")
    if extra:
        sensitivity(data + [pair for path in extra for pair in read(path)])
    (out/"results.tex").write_text("\n".join(contents))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv)>1 else "runs"), list(map(Path,sys.argv[2:])))
