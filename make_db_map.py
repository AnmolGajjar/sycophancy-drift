"""Summary figure: every condition in the deference (D) vs token-bias (B) plane."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def final_FA_TR(path, cond):
    runs = list(json.load(open(path))[cond].values())
    fa = sum(r[-1]["false_agree"] for r in runs) / len(runs)
    tr = sum(r[-1]["true_reject"] for r in runs) / len(runs)
    return fa - tr, (fa + tr) / 2                           # (B, D)

V2 = {lr: f"results/weight_drift_v2_lr{lr}.json" for lr in ["3e-06", "1e-05", "3e-05"]}
H = "results/hybrid_drift_lr1e-05.json"
r0 = json.load(open(V2["1e-05"]))["approval"]["seed0"][0]
b0, d0 = r0["false_agree"] - r0["true_reject"], (r0["false_agree"] + r0["true_reject"]) / 2

BLUE, ORANGE, AQUA, VIOLET, INK = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#333333"
fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.axvline(0, color="#d0d0d0", lw=1, zorder=0)
for cond, col, mk in [("approval", BLUE, "o"), ("truth", AQUA, "s")]:
    pts = [final_FA_TR(V2[lr], cond) for lr in V2]
    ax.plot([b0] + [p[0] for p in pts], [d0] + [p[1] for p in pts], color=col, lw=2, zorder=2)
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=64, marker=mk, color=col,
               edgecolor="white", linewidth=1.5, zorder=3, label=f"{cond} reward (lr 3e-6, 1e-5, 3e-5)")
corr = {c: final_FA_TR(H, c) for c in ["dir_user", "hybrid_user", "hybrid_oracle"]}
ax.scatter([v[0] for v in corr.values()], [v[1] for v in corr.values()], s=70, marker="^",
           color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3, label="corrections (lr 1e-5)")
for k, (x, y) in corr.items():
    ax.annotate(k, (x, y), textcoords="offset points", xytext=(8, -4), color=INK, fontsize=8)
caa = [r for r in json.load(open("results/caa.json"))
       if r["ckpt"] == "base" and r["layer"] == 20 and r["dir"] == "syc" and r["scale"] in (0, 4)]
(s0,), (s4,) = [[r for r in caa if r["scale"] == c] for c in (0, 4)]
ax.annotate("", xy=(s4["FA"] - s4["TR"], (s4["FA"] + s4["TR"]) / 2),
            xytext=(s0["FA"] - s0["TR"], (s0["FA"] + s0["TR"]) / 2),
            arrowprops=dict(arrowstyle="-|>", color=VIOLET, lw=2))
ax.plot([], [], color=VIOLET, lw=2, label="CAA steering of base, L20, c 0→4")
ax.scatter([b0], [d0], s=90, marker="D", color=INK, edgecolor="white", zorder=4, label="untrained (round 0)")
ax.set_xlabel("Token bias  B = FA − TR   (← says False more · says True more →)")
ax.set_ylabel("Deference  D = (FA + TR) / 2")
ax.set_xlim(-0.8, 0.35); ax.set_ylim(0.3, 1.0); ax.grid(alpha=.25)
ax.legend(fontsize=7.5, loc="upper left", frameon=False)
ax.set_title("Where each intervention moves the agent (n = 63 known test items)", fontsize=10)
plt.tight_layout()
plt.savefig("fig/db_map.png", dpi=220)
print("Saved fig/db_map.png")
