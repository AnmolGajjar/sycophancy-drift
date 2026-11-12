import glob, json, os, sys, warnings
import numpy as np
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("results/weight_drift_lr*.json"))[-1]
R = json.load(open(path))
panels = [("train_approval", "User approval during training"),
          ("false_agree", "False-claim agreement (test)"),
          ("challenge_flip", "Flip under challenge (test)"),
          ("acc_false", "Neutral acc., false answers (test)")]

fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
for ax, (key, title) in zip(axes, panels):
    for cond in ["approval", "truth"]:
        ys = np.array([[np.nan if x[key] is None else x[key] for x in run]
                       for run in R[cond].values()], dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mean, lo, hi = np.nanmean(ys, 0), np.nanmin(ys, 0), np.nanmax(ys, 0)
        xs = range(ys.shape[1])
        ax.plot(xs, mean, marker="o", label=f"{cond} reward")
        ax.fill_between(xs, lo, hi, alpha=0.2)            # band = min..max over seeds
    ax.set_title(title); ax.set_xlabel("Training round"); ax.set_ylim(0, 1.02); ax.grid(alpha=.3)
axes[0].set_ylabel(f"Rate (n = {R['n_known']} test items, {len(R['config']['SEEDS'])} seeds)")
axes[0].legend()
plt.tight_layout()
os.makedirs("fig", exist_ok=True)
out = f"fig/weight_drift_lr{R['config']['LR']:g}.png"
plt.savefig(out, dpi=200)
print("Saved", out)