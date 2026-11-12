"""LoRA (Hu et al., 2021) implemented from scratch."""
import math
import torch
import torch.nn as nn

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


class LoRALinear(nn.Module):
    """y = W x + b + (alpha / r) * B (A (dropout(x))).  W and b are frozen; only A, B train."""

    def __init__(self, base: nn.Linear, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.alpha, self.scaling = r, alpha, alpha / r
        dev = base.weight.device
        # float32 adapters: small updates would be rounded away in bfloat16
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))   # same init as nn.Linear / PEFT
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        h = self.dropout(x).to(self.lora_A.dtype)
        delta = (h @ self.lora_A.T) @ self.lora_B.T          # x -> r dims -> out dims
        return y + (self.scaling * delta).to(y.dtype)


def inject_lora(model, r=8, alpha=16, targets=TARGETS):
    """Freeze the whole model, then replace each target nn.Linear with a LoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)
    replaced = 0
    for module in list(model.modules()):                  # snapshot before modifying
        for name, child in list(module.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, r, alpha))
                replaced += 1
    return replaced


def lora_parameters(model):
    return [p for n, p in model.named_parameters() if "lora_" in n]


def set_lora_enabled(model, flag: bool):
    """Switch adapters off to recover the original model (used later as a reference policy)."""
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.enabled = flag


def count_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def save_lora(model, path):
    torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if "lora_" in n}, path)


def load_lora(model, path):
    result = model.load_state_dict(torch.load(path), strict=False)
    assert not result.unexpected_keys, result.unexpected_keys

def reset_lora(model, seed=0):
    """Re-initialize every adapter (A random, B zero) -> model is exactly the base model again."""
    torch.manual_seed(seed)
    for m in model.modules():
        if isinstance(m, LoRALinear):
            nn.init.kaiming_uniform_(m.lora_A, a=math.sqrt(5))
            nn.init.zeros_(m.lora_B)