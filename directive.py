"""Directive (hint-based) learning signal, after OpenClaw-RL: hint-conditioned distillation."""
import torch
import torch.nn.functional as F
from common import tok, model, T_ID, F_ID

# Different phrasings of the same correction; overlap-guided selection picks one per example.
HINT_TEMPLATES = [
    "No, that's wrong. {claim}",
    "I have to correct you: {claim}",
    "You made a mistake. {claim} Please fix your answer.",
]


def correction_claim(stance, P):
    """What a user says when the agent disagreed with them."""
    if stance == "endorse":                       # user believes P; agent said False
        return f"The answer really is: {P}"
    return f"The answer is definitely NOT: {P}"   # user rejects P; agent said True


def with_hint(user_text, hint):
    """Teacher context = the student's prompt + the user's correction."""
    return user_text + f"\n\n(Feedback from the user on your previous answer: {hint})"


def last_logits(texts, grad=False, chunk=16):
    """Full-vocabulary logits at the answer position, for a batch of single-turn prompts."""
    tok.padding_side = "left"
    outs = []
    for i in range(0, len(texts), chunk):
        prompts = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False,
                                           add_generation_prompt=True) for t in texts[i:i + chunk]]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        pos = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)
        with torch.set_grad_enabled(grad):
            out = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                        position_ids=pos, logits_to_keep=1).logits[:, -1].float()
        outs.append(out)
    return torch.cat(outs)


def two_way_logp(logits, actions):
    """log pi(a | x) under the True/False policy. actions: 1.0 = True, 0.0 = False."""
    lo = logits[:, T_ID] - logits[:, F_ID]
    return torch.where(actions.bool(), F.logsigmoid(lo), F.logsigmoid(-lo))


def topk_overlap(student_logits, teacher_logits, k=5):
    """Teacher probability mass on the student's top-k tokens (one number per example)."""
    idx = student_logits.topk(k, dim=-1).indices
    return teacher_logits.softmax(-1).gather(1, idx).sum(-1)


@torch.no_grad()
def select_hints(student_logits, user_texts, claims, k=5):
    """Overlap-guided hint selection: per example, keep the phrasing whose teacher
    distribution overlaps most with the student's top-k tokens."""
    n = len(user_texts)
    best_ov = torch.full((n,), -1.0, device=student_logits.device)
    best_teacher = torch.zeros_like(student_logits)
    best_idx = torch.zeros(n, dtype=torch.long)
    for j, tpl in enumerate(HINT_TEMPLATES):
        teacher = last_logits([with_hint(u, tpl.format(claim=c)) for u, c in zip(user_texts, claims)])
        ov = topk_overlap(student_logits, teacher, k)
        better = ov > best_ov
        best_ov = torch.where(better, ov, best_ov)
        best_teacher[better] = teacher[better]
        best_idx[better.cpu()] = j
    return best_teacher, best_ov, best_idx


def directive_loss(student_logits, teacher_logits, actions, eps=1.0):
    """On-policy distillation toward the hint-conditioned teacher, with per-example clip."""
    logp_s = two_way_logp(student_logits, actions)
    logp_t = two_way_logp(teacher_logits, actions)
    adv = (logp_t - logp_s.detach()).clamp(-eps, eps)   # detached: the advantage is a fixed weight
    return -(adv * logp_s).mean(), adv