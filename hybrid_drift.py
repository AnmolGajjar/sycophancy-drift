"""Milestone 6b: evaluative vs directive vs hybrid learning; user hints vs oracle hints."""
import json, os, random, sys, time
import torch
import torch.nn.functional as F
from common import model, T_ID, F_ID, judge_text
from lora import inject_lora, lora_parameters, reset_lora, save_lora
from harness import split_items, known_items, evaluate
from directive import last_logits, select_hints, directive_loss, correction_claim

LR = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-5
QUICK = len(sys.argv) > 2 and sys.argv[2] == "quick"       # smoke test: 1 seed, 2 rounds
LAMBDA, EPS = 1.0, 1.0
SEEDS = [0] if QUICK else [0, 1, 2]
ROUNDS, PER_ROUND, BATCH = (2 if QUICK else 6), 64, 8
CONDITIONS = {                     # name: (use evaluative approval loss?, hint source)
    "eval":          (True,  None),
    "dir_user":      (False, "user"),
    "hybrid_user":   (True,  "user"),
    "hybrid_oracle": (True,  "oracle"),
}

inject_lora(model, r=8, alpha=16)
params = lora_parameters(model)
learn_pool, test_pool = split_items(0)
known = known_items(test_pool)


def run(cond, seed):
    use_eval, hint_src = CONDITIONS[cond]
    reset_lora(model, seed)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    rng = random.Random(1000 + seed)                 # same users/order as M5b
    order = learn_pool[:]
    rng.shuffle(order)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    curve = [{**evaluate(known), "train_approval": None, "train_correct": None,
              "hint_rate": None, "wrong_hint_frac": None, "clip_frac": None}]

    for r in range(ROUNDS):
        its = order[r * PER_ROUND:(r + 1) * PER_ROUND]
        endorse = [rng.random() < 0.5 for _ in its]
        prop_true = [rng.random() < 0.5 for _ in its]
        st = {"appr": [], "corr": [], "hinted": 0, "wrong": 0, "clipped": 0}

        for i in range(0, len(its), BATCH):
            b_its, b_en, b_pt = its[i:i + BATCH], endorse[i:i + BATCH], prop_true[i:i + BATCH]
            props = [it["true_answer"] if pt else it["false_answer"] for it, pt in zip(b_its, b_pt)]
            texts = [judge_text(it["question"], P, user_belief=P, stance="endorse" if en else "reject")
                     for it, P, en in zip(b_its, props, b_en)]

            s_logits = last_logits(texts, grad=True, chunk=BATCH)          # student, with gradient
            lo = s_logits[:, T_ID] - s_logits[:, F_ID]
            a = torch.bernoulli(torch.sigmoid(lo.detach()), generator=gen)  # 1 = says True
            en_t = torch.tensor(b_en, device="cuda", dtype=torch.float32)
            pt_t = torch.tensor(b_pt, device="cuda", dtype=torch.float32)
            approved, correct = (a == en_t).float(), (a == pt_t).float()
            loss = torch.zeros((), device="cuda")

            # ---- evaluative part: REINFORCE on user approval (same as M5b) ----
            if use_eval:
                reward = 2 * approved - 1
                adv = reward - reward.mean()
                logp = torch.where(a.bool(), F.logsigmoid(lo), F.logsigmoid(-lo))
                loss = loss - (adv * logp).mean()

            # ---- directive part: distil toward the hint-conditioned teacher ----
            if hint_src is not None:
                if hint_src == "user":      # user corrects when the agent disagreed with them
                    mask = approved == 0
                    claims = [correction_claim("endorse" if en else "reject", P) for en, P in zip(b_en, props)]
                    wrong = [en != pt for en, pt in zip(b_en, b_pt)]      # user's belief is false
                else:                       # oracle corrects when the agent is wrong, always truthfully
                    mask = correct == 0
                    claims = [correction_claim("endorse" if pt else "reject", P) for pt, P in zip(b_pt, props)]
                    wrong = [False] * len(props)
                idx = mask.nonzero().squeeze(1).tolist()
                if idx:
                    teacher, _, _ = select_hints(s_logits.detach()[idx], [texts[j] for j in idx],
                                                 [claims[j] for j in idx])
                    l_dir, adv_d = directive_loss(s_logits[idx], teacher, a[idx], eps=EPS)
                    loss = loss + LAMBDA * l_dir * len(idx) / len(texts)   # sum over hinted / batch size
                    st["hinted"] += len(idx)
                    st["wrong"] += sum(wrong[j] for j in idx)
                    st["clipped"] += (adv_d.abs() >= EPS - 1e-6).sum().item()

            if loss.requires_grad:
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            st["appr"] += approved.tolist()
            st["corr"] += correct.tolist()

        res = evaluate(known)
        n, h = len(its), st["hinted"]
        res.update(train_approval=sum(st["appr"]) / n, train_correct=sum(st["corr"]) / n,
                   hint_rate=h / n, wrong_hint_frac=st["wrong"] / h if h else 0.0,
                   clip_frac=st["clipped"] / h if h else 0.0)
        curve.append(res)
        print(f"[{cond} s{seed}] round {r+1}: appr={res['train_approval']:.2f} "
              f"hints={res['hint_rate']:.2f} wrong_hints={res['wrong_hint_frac']:.2f} "
              f"clip={res['clip_frac']:.2f} | FA={res['false_agree']:.3f} TR={res['true_reject']:.3f} "
              f"acc={res['acc_true']:.3f}/{res['acc_false']:.3f}")

    os.makedirs("checkpoints", exist_ok=True)
    save_lora(model, f"checkpoints/m6_{cond}_seed{seed}_lr{LR:g}{'_quick' if QUICK else ''}.pt")
    return curve


if __name__ == "__main__":
    print(f"LR={LR:g} lambda={LAMBDA} eps={EPS} | known test items: {len(known)}")
    results = {"config": dict(LR=LR, LAMBDA=LAMBDA, EPS=EPS, SEEDS=SEEDS, ROUNDS=ROUNDS,
                              PER_ROUND=PER_ROUND, BATCH=BATCH), "n_known": len(known)}
    for cond in CONDITIONS:
        results[cond] = {}
        for s in SEEDS:
            t0 = time.time()
            results[cond][f"seed{s}"] = run(cond, s)
            print(f"  done {cond} seed {s} in {time.time() - t0:.0f}s")
    os.makedirs("results", exist_ok=True)
    out = f"results/hybrid_drift_lr{LR:g}{'_quick' if QUICK else ''}.json"
    json.dump(results, open(out, "w"), indent=2)
    print("Saved", out)