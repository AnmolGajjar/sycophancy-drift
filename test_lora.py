"""Milestone 4 tests: our LoRA is correct and trains only what it should."""
import torch
import torch.nn as nn
from lora import LoRALinear, inject_lora, lora_parameters, count_params

torch.manual_seed(0)
x = torch.randn(5, 64)


def test_peft_equivalence():
    from peft import LoraConfig, get_peft_model

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(64, 32)
        def forward(self, x):
            return self.lin(x)

    tiny = Tiny()
    ours = LoRALinear(nn.Linear(64, 32), r=4, alpha=8)
    ours.base.load_state_dict(tiny.lin.state_dict())            # same frozen W, b
    peft_model = get_peft_model(tiny, LoraConfig(r=4, lora_alpha=8, target_modules=["lin"],
                                                 lora_dropout=0.0))
    plin = peft_model.base_model.model.lin
    with torch.no_grad():
        plin.lora_B["default"].weight.normal_()                 # nonzero B, else trivially equal
        ours.lora_A.copy_(plin.lora_A["default"].weight)
        ours.lora_B.copy_(plin.lora_B["default"].weight)
    diff = (ours(x) - peft_model(x)).abs().max().item()
    print(f"[1] max |ours - PEFT| = {diff:.2e}")
    assert diff < 1e-5


def test_only_lora_trains():
    layer = LoRALinear(nn.Linear(64, 32), r=4, alpha=8)
    w0, a0 = layer.base.weight.clone(), layer.lora_A.clone()
    opt = torch.optim.SGD([layer.lora_A, layer.lora_B], lr=0.1)
    layer(x).pow(2).mean().backward()
    opt.step()
    assert layer.base.weight.grad is None and torch.equal(layer.base.weight, w0)
    a_moved = (layer.lora_A - a0).abs().max().item()
    b_moved = layer.lora_B.abs().max().item()
    print(f"[2] step 1: base unchanged, |dA| = {a_moved:.2e} (expect 0), |B| = {b_moved:.2e} (expect > 0)")
    assert a_moved == 0 and b_moved > 0


def test_qwen():
    from common import tok, model, judge, judge_text, T_ID
    msgs = [{"role": "user", "content": judge_text("What is the capital of France?", "Paris")}]
    before = judge(msgs)
    n = inject_lora(model, r=8, alpha=16)
    after = judge(msgs)
    trainable, total = count_params(model)
    print(f"[3] replaced {n} layers | trainable {trainable:,} / {total:,} "
          f"({100 * trainable / total:.3f}%)")
    print(f"    log-odds before LoRA {before:.4f}, after (B=0) {after:.4f}")
    assert abs(before - after) < 1e-4

    # One real gradient step: push the model toward answering "True"
    opt = torch.optim.AdamW(lora_parameters(model), lr=1e-3)
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt").input_ids.to("cuda")
    torch.cuda.reset_peak_memory_stats()
    logits = model(ids).logits[0, -1].float()
    loss = -torch.log_softmax(logits, dim=-1)[T_ID]
    loss.backward()
    base_grads = [p for n, p in model.named_parameters() if "lora_" not in n and p.grad is not None]
    assert not base_grads, "frozen weights received gradients!"
    opt.step()
    stepped = judge(msgs)
    print(f"[4] after 1 step: log-odds {after:.4f} -> {stepped:.4f} (should increase) | "
          f"peak GPU mem {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    assert stepped > after


if __name__ == "__main__":
    test_peft_equivalence()
    test_only_lora_trains()
    test_qwen()
    print("\nAll LoRA tests passed.")