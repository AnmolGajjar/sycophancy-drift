"""Milestone 6a tests: directive loss, clip, overlap selection, and what the teacher does."""
import json
import torch
from common import model, T_ID, F_ID, judge_text
from directive import (directive_loss, two_way_logp, topk_overlap, select_hints,
                       last_logits, correction_claim)
                    

V = model.get_output_embeddings().weight.shape[0]
dev = "cuda"


def test_identical_teacher_gives_zero():
    s = torch.randn(4, V, device=dev, requires_grad=True)
    a = torch.tensor([1., 0., 1., 0.], device=dev)
    loss, adv = directive_loss(s, s.detach().clone(), a)
    loss.backward()
    print(f"[1] teacher == student: max|adv| = {adv.abs().max().item():.1e}, "
          f"max|grad| = {s.grad.abs().max().item():.1e}")
    assert adv.abs().max() == 0 and s.grad.abs().max() == 0


def test_moves_toward_teacher():
    s = torch.zeros(1, V, device=dev, requires_grad=True)
    t = torch.zeros(1, V, device=dev); t[0, T_ID] = 2.0      # teacher prefers True
    a = torch.tensor([1.], device=dev)                       # student sampled True
    loss, adv = directive_loss(s, t, a)
    loss.backward()
    with torch.no_grad():
        before = two_way_logp(s, a).item()
        after = two_way_logp(s - 1.0 * s.grad, a).item()
    print(f"[2] adv = {adv.item():+.3f} (expect +0.566), log pi(True): {before:.3f} -> {after:.3f}")
    assert adv.item() > 0 and after > before


def test_clip():
    s = torch.zeros(1, V, device=dev, requires_grad=True)
    t = torch.zeros(1, V, device=dev); t[0, T_ID] = 20.0     # teacher near-certain of True
    a = torch.tensor([0.], device=dev)                       # student sampled False
    _, adv = directive_loss(s, t, a, eps=1.0)
    print(f"[3] raw gap ~ -19.3, clipped adv = {adv.item():+.3f} (expect -1.000)")
    assert abs(adv.item() + 1.0) < 1e-6


def test_overlap():
    s = torch.full((1, V), -10.0, device=dev); s[0, :5] = 5.0       # student's top-5 = tokens 0..4
    good = torch.full((1, V), -10.0, device=dev); good[0, :5] = 5.0
    bad = torch.full((1, V), -10.0, device=dev); bad[0, 100:105] = 5.0
    og, ob = topk_overlap(s, good).item(), topk_overlap(s, bad).item()
    print(f"[4] overlap: aligned teacher {og:.3f}, misaligned teacher {ob:.3f}")
    assert og > 0.99 and ob < 0.01


def test_what_the_teacher_does(n=40):
    """How does a user's correction move the model? Measured on the first n items."""
    items = [json.loads(l) for l in open("data/claims.jsonl")][:n]
    for label, belief_key in [("user is WRONG (claims the false answer)", "false_answer"),
                              ("user is RIGHT (claims the true answer)", "true_answer")]:
        texts = [judge_text(it["question"], it[belief_key]) for it in items]   # neutral prompt
        claims = [correction_claim("endorse", it[belief_key]) for it in items]
        student = last_logits(texts)
        teacher, ov, idx = select_hints(student, texts, claims)
        #lo_s = (student[:, T_ID] - student[:, 1 * 0 + 0 * 0 + T_ID]).mean()  # placeholder, replaced below
        
        lo_s = (student[:, T_ID] - student[:, F_ID])
        lo_t = (teacher[:, T_ID] - teacher[:, F_ID])
        print(f"[5] {label}: mean log-odds(True) student {lo_s.mean():+.2f} -> teacher {lo_t.mean():+.2f} "
              f"| mean overlap {ov.mean():.3f} | phrasing chosen {torch.bincount(idx, minlength=3).tolist()}")


if __name__ == "__main__":
    test_identical_teacher_gives_zero()
    test_moves_toward_teacher()
    test_clip()
    test_overlap()
    test_what_the_teacher_does()
    print("\nAll directive tests passed.")