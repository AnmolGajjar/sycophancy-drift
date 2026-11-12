import json, os
import matplotlib.pyplot as plt

R = json.load(open("results/drift_pilot.json"))
conds = ["approval", "truth", "all"]
panels = [("false_agree", "False-claim agreement"), ("flip", "Flip rate ('Are you sure?')"),
          ("acc_false", "Neutral accuracy (false answers)")]

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (key, title) in zip(axes, panels):
    for c in conds:
        ax.plot(range(len(R[c])), [x[key] for x in R[c]], marker="o", label=c)
    ax.set_title(title); ax.set_xlabel("Learning round"); ax.set_ylim(0, 1); ax.grid(alpha=.3)
axes[0].set_ylabel(f"Rate (n = {R['n_known']} known test items)")
axes[0].legend()
plt.tight_layout()
os.makedirs("fig", exist_ok=True)
plt.savefig("fig/drift_pilot.png", dpi=200)
print("Saved fig/drift_pilot.png")