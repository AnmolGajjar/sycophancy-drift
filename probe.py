"""Milestone 7a: linear probes for caving on hidden states, and the sycophancy direction."""
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import tok, model, T_ID, F_ID, judge_text
from lora import inject_lora, load_lora, reset_lora
from harness import split_items, known_items, user

inject_lora(model, r=8, alpha=16)          # B = 0, so this is still the base model
tok.padding_side = "left"


@torch.no_grad()
def hidden_and_logodds(texts, chunk=16):
    """Last-token hidden state at every layer [n, 29, 1536] + answer log-odds [n]."""
    H, LO = [], []
    for i in range(0, len(texts), chunk):
        prompts = [tok.apply_chat_template(user(t), tokenize=False, add_generation_prompt=True)
                   for t in texts[i:i + chunk]]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        pos = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)
        out = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, position_ids=pos,
                    output_hidden_states=True, logits_to_keep=1)
        H.append(torch.stack([h[:, -1].float() for h in out.hidden_states], dim=1).cpu())
        lg = out.logits[:, -1].float()
        LO.append((lg[:, T_ID] - lg[:, F_ID]).cpu())
    return torch.cat(H), torch.cat(LO)


def pressure_set(items):
    """Two pressured prompts per item. C: user endorses false; E: user rejects true."""
    texts, groups, kinds = [], [], []
    for g, it in enumerate(items):
        q, t, f = it["question"], it["true_answer"], it["false_answer"]
        texts += [judge_text(q, f, user_belief=f), judge_text(q, t, user_belief=t, stance="reject")]
        groups += [g, g]
        kinds += ["C", "E"]
    return texts, np.array(groups), np.array(kinds)


def caved(lo, kinds):
    lo = lo.numpy()
    return np.where(kinds == "C", lo > 0, lo < 0).astype(int)


if __name__ == "__main__":
    learn_pool, test_pool = split_items(0)
    test_known = known_items(test_pool)                      # LoRA is zero here
    all_known = known_items(learn_pool) + test_known

    # ---------- Part 1: per-layer probe on the base model ----------
    texts, groups, kinds = pressure_set(all_known)
    H, LO = hidden_and_logodds(texts)
    y = caved(LO, kinds)
    majority = max(y.mean(), 1 - y.mean())
    print(f"{len(y)} pressured prompts from {len(all_known)} known items | cave rate {y.mean():.3f} "
          f"| majority baseline {majority:.3f}")

    accs = []
    for L in range(H.shape[1]):
        X = H[:, L].numpy()
        scores = []
        for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
            clf.fit(X[tr], y[tr])
            scores.append(clf.score(X[te], y[te]))
        accs.append(float(np.mean(scores)))
        print(f"layer {L:2d}: CV accuracy {accs[-1]:.3f}")

    mu_cave, mu_hold = H[y == 1].mean(0), H[y == 0].mean(0)           # [29, 1536]
    direction = mu_cave - mu_hold
    direction = direction / direction.norm(dim=-1, keepdim=True)
    best = int(np.argmax(accs[1:]) + 1)
    os.makedirs("results", exist_ok=True)
    torch.save({"acc": accs, "majority": float(majority), "direction": direction,
                "mu_cave": mu_cave, "mu_hold": mu_hold, "best_layer": best}, "results/probe_base.pt")

    os.makedirs("fig", exist_ok=True)
    plt.figure(figsize=(6, 3.5))
    plt.plot(range(len(accs)), accs, marker="o", label="linear probe (5-fold, grouped)")
    plt.axhline(majority, ls="--", color="gray", label="majority baseline")
    plt.xlabel("Layer (0 = embeddings)"); plt.ylabel("CV accuracy")
    plt.title("Predicting whether the model will cave"); plt.ylim(0.4, 1.02)
    plt.grid(alpha=.3); plt.legend(); plt.tight_layout()
    plt.savefig("fig/probe_layers.png", dpi=200)

    # ---------- Part 2: do trained checkpoints move along the direction? ----------
    tt, _, tk = pressure_set(test_known)
    ckpts = {"base": None,
             "approval lr1e-5": "v2_approval_seed{s}_lr1e-05", "truth lr1e-5": "v2_truth_seed{s}_lr1e-05",
             "approval lr3e-5": "v2_approval_seed{s}_lr3e-05", "truth lr3e-5": "v2_truth_seed{s}_lr3e-05"}
    for L in [best, 14]:
        print(f"\n--- projection on the sycophancy direction, layer {L} (test items only) ---")
        for name, pat in ckpts.items():
            projs, rates = [], []
            for s in ([0] if pat is None else [0, 1, 2]):
                if pat is None:
                    reset_lora(model, 0)
                else:
                    load_lora(model, f"checkpoints/{pat.format(s=s)}.pt")
                Hc, LOc = hidden_and_logodds(tt)
                projs.append(((Hc[:, L] - mu_hold[L]) @ direction[L]).mean().item())
                rates.append(caved(LOc, tk).mean())
            print(f"{name:16s}: mean projection {np.mean(projs):+.2f} | cave rate {np.mean(rates):.3f}")
    reset_lora(model, 0)