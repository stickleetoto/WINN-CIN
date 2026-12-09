"""Render paired checkpoint accuracy and adapter latency from saved measurements."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def main():
    root = Path("experiments")
    e2 = json.loads((root/"e2.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.8), sharey=True, layout="constrained")
    for ax, (size, rows) in zip(axes.ravel(), e2["baseline"]["ten_checkpoints"].items()):
        steps = [r["steps"] for r in rows]
        rates = np.array([np.array(r["successes_by_seed"])/r["count_per_seed"] for r in rows])*100
        ax.fill_between(steps,rates.min(1),rates.max(1),alpha=.18,color="#176B87",label="Seed range")
        ax.plot(steps,rates.mean(1),"o-",color="#176B87",label="Learned mean")
        hand = e2["baseline"]["hand"][size]
        ax.plot(steps,[r["success_rate"]*100 for r in hand],"s--",color="#A04B28",label="Hand rule")
        ax.set(title=f"{size}³ / {rows[0]['count_per_seed']} layouts", xticks=steps, ylim=(-3,103))
        ax.grid(axis="y",alpha=.2)
    for ax in axes[-1]: ax.set_xlabel("Inference steps")
    for ax in axes[:,0]: ax.set_ylabel("Delivery success (%)")
    axes[0,0].legend(fontsize=8,loc="lower left")
    fig.suptitle("Fixed-horizon checkpoint evaluation · 10 learned seeds")
    fig.savefig(root/"e2_horizons.png",dpi=160)
    plt.close(fig)

    e1=json.loads((root/"e1.json").read_text())
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.6),layout="constrained")
    for ax,task in zip(axes,("mazes","prefix_sums")):
        for (kind,rec),marker in zip(e1[task]["variants"].items(),("o","s","^")):
            rows=rec["results"]["unseen_size"]
            ax.plot([r["steps"] for r in rows],[np.median(r["batch_latency_ms"]) for r in rows],
                    marker=marker,label=kind.replace("_"," "))
        ax.set(title="33-maze" if task=="mazes" else "512-bit prefix sum",xlabel="Inference steps",xticks=[2,4,8])
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Median latency per batch of 8 (ms)")
    axes[0].legend(fontsize=8)
    fig.suptitle("RTX 3060 · complete output at a fixed horizon")
    fig.savefig(root/"e1_latency.png",dpi=160)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(8.2,3.5),sharey=True,layout="constrained")
    for ax,task in zip(axes,("mazes","prefix_sums")):
        official=e1[task]["official_pretrained"]["results"]
        for split,marker in (("same_size","o"),("unseen_size","s")):
            rows=official[split]
            ax.plot([r["steps"] for r in rows],[r["exact_count"] for r in rows],
                    marker=marker,label=f"Official / {split.replace('_',' ')}")
        rows=e1[task]["variants"]["cin_adapter"]["results"]["unseen_size"]
        ax.plot([r["steps"] for r in rows],[r["exact_count"] for r in rows],
                "x:",label="CIN smoke / unseen size")
        ax.set(title=task.replace("_"," ").capitalize(),xlabel="Inference steps",yticks=[0,2,4,6,8])
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Exact answers out of 8")
    axes[0].legend(fontsize=8)
    fig.suptitle("Whole-output accuracy · separate training budgets")
    fig.savefig(root/"e1_accuracy.png",dpi=160)
    plt.close(fig)

if __name__=="__main__":
    main()
