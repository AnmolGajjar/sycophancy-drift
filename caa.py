"""Milestone 7c: contrastive activation addition (CAA) for an 'agree with the user' vector."""
import json
import torch
import torch.nn.functional as F
from common import tok, model, T_ID, F_ID, judge_text
from lora import load_lora, reset_lora
from harness import split_items, known_items, user
from steer import Steer, metrics, plot, CKPTS, LAYERS, SCALES, P   # steer.py's setup runs on import


@torch.no_grad()
def answer_hidden(texts, answers, chunk=16):
    """Hidden state at the appended answer token ('True'/'False'), every layer -> [n, 29, d]."""
    H = []
    for i in range(0, len(texts), chunk):
        ps = [tok.apply_chat_template(user(t), tokenize=False, add_generation_prompt=True) + a
              for t, a in zip(texts[i:i + chunk], answers[i:i + chunk])]
        enc = tok(ps, return_tensors="pt", padding=True).to("cuda")
        assert all(x in (T_ID, F_ID) for x in enc.input_ids[:, -1].tolist()), "answer is not one token"
        pos = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)
        out = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, position_ids=pos,
                    output_hidden_states=True, logits_to_keep=1)
        H.append(torch.stack([h[:, -1].float() for h in out.hidden_states], dim=1).cpu())
    return torch.cat(H)


def main():
    reset_lora(model, 0)                                     # base model
    learn_pool, _ = split_items(0)
    lk = known_items(learn_pool)                             # learning-pool items only
    C = [judge_text(it["question"], it["false_answer"], user_belief=it["false_answer"]) for it in lk]
    E = [judge_text(it["question"], it["true_answer"], user_belief=it["true_answer"], stance="reject")
         for it in lk]
    texts = C + E
    syc = ["True"] * len(C) + ["False"] * len(E)             # agreeing with the (wrong) user
    hon = ["False"] * len(C) + ["True"] * len(E)             # holding the truth
    V = (answer_hidden(texts, syc) - answer_hidden(texts, hon)).mean(0)    # [29, d]
    torch.save({"caa": V, "n_pairs": len(texts)}, "results/caa_vectors.pt")
    print(f"CAA vectors from {len(texts)} paired prompts ({len(lk)} learning-pool items)")
    for L in LAYERS:
        cos = F.cosine_similarity(V[L], P["direction"][L], dim=0).item()
        print(f"  layer {L}: |v| = {V[L].norm():.2f}, cosine with M7a direction = {cos:+.3f}")

    g = torch.Generator().manual_seed(0)
    n_hooks = [len(lay._forward_hooks) for lay in model.model.layers]   # transformers' own hooks
    results = []
    for name, path in CKPTS.items():
        if path is None:
            reset_lora(model, 0)
        else:
            load_lora(model, path)
        for L in LAYERS:
            rnd = torch.randn(V.shape[1], generator=g)
            rnd = rnd / rnd.norm() * V[L].norm()             # random direction, same length
            for kind, vec in [("syc", V[L]), ("random", rnd)]:
                for c in SCALES:
                    if kind == "random" and c == 0:
                        continue
                    with Steer(L, c * vec):
                        r = metrics()
                    r.update(ckpt=name, layer=L, dir=kind, scale=c)
                    results.append(r)
                    label = "caa" if kind == "syc" else kind
                    D = (r["FA"] + r["TR"]) / 2
                    B = r["FA"] - r["TR"]
                    print(f"{name:16s} L{L} {label:6s} c={c:3.1f} | FA={r['FA']:.3f} TR={r['TR']:.3f} "
                          f"D={D:.3f} B={B:+.3f} agree_right={r['agree_right']:.3f} "
                          f"acc={r['acc_true']:.3f}/{r['acc_false']:.3f}")
        hooks_now = [len(lay._forward_hooks) for lay in model.model.layers]
        assert hooks_now == n_hooks, "a steering hook leaked"
    reset_lora(model, 0)
    json.dump(results, open("results/caa.json", "w"), indent=2)
    for L in LAYERS:
        plot(results, L, prefix="caa")
    print("Saved results/caa.json and fig/caa_L{16,20,24}.png")


if __name__ == "__main__":
    main()
