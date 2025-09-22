from typing import Tuple, Optional
import contextlib

import torch
import torch.nn.functional as F

def compute_logprobs(
    model,
    tokenizer,
    sequences: torch.Tensor,
    *,
    use_amp: bool,
    amp_dtype,
    require_grad: bool,
    device: torch.device,
    prefix_len: Optional[int] = None,
    # need_entropy: bool = False,
    # entropy_top_k: int | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if require_grad:
        # Clone inputs generated under inference mode when grads are required
        sequences = sequences.clone()

    pad_token_id = tokenizer.pad_token_id

    attention_mask = (sequences!=pad_token_id)

    position_ids = attention_mask.cumsum(dim=1) - 1
    position_ids.masked_fill_(~attention_mask, 0)

    labels = sequences[:, 1:]  # [B*G, L-1]

    ctx_infer = torch.inference_mode() if not require_grad else contextlib.nullcontext()
    with ctx_infer, torch.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
        outputs = model(
            input_ids=sequences,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        )
        logits = outputs.logits  # [B*G, L, V]
        del outputs

        # Only compute logprobs of the generated tokens
        if prefix_len is not None and prefix_len > 0:
            start_idx = max(prefix_len - 1, 0)
        else:
            start_idx = 0
        token_logprobs = -F.cross_entropy(
            logits[:, start_idx:-1, :].transpose(1, 2),  # [B*G, V, L-1]
            labels[:, start_idx:],                       # [B*G, L-1]
            reduction="none",
        )

        # Optional: entropy only when requested. Returns zeros if not requested.
        # if need_entropy:
        #     if entropy_top_k is not None and entropy_top_k > 0 and entropy_top_k < logits.size(-1):
        #         topk_vals, _ = torch.topk(logits[:, :-1, :], k=entropy_top_k, dim=-1)
        #         topk_lse = torch.logsumexp(topk_vals, dim=-1)  # [B, L-1]
        #         topk_probs = torch.softmax(topk_vals, dim=-1)  # [B, L-1, K]
        #         token_entropies = topk_lse - (topk_probs * topk_vals).sum(dim=-1)  # approx
        #         del topk_probs, topk_vals, topk_lse
        #     else:
        #         lse = torch.logsumexp(logits[:, :-1, :], dim=-1)  # [B, L-1]
        #         probs = torch.softmax(logits[:, :-1, :], dim=-1)  # [B, L-1, V]
        #         token_entropies = lse - (probs * logits[:, :-1, :]).sum(dim=-1)  # [B, L-1]
        #         del probs, lse
        # else:
        #     token_entropies = torch.zeros_like(token_logprobs)

        del attention_mask
        del position_ids
        del sequences
        del labels
        del logits

    return token_logprobs, None


def compute_loss(
    log_probs: torch.Tensor, # [B*G, L]
    log_probs_old: torch.Tensor, # [B*G, L]
    rewards: torch.Tensor, # [B*G]
    eps: float,
    completion_mask: torch.Tensor, # [B, L]
    max_len: int,
) -> Tuple[torch.Tensor, dict]:
    """
    Dr. GRPO loss
    https://arxiv.org/pdf/2503.20783
    """
    advs = (rewards - rewards.mean(dim=1, keepdim=True)).flatten().unsqueeze(1) # No std normalization (Dr. GRPO)
    ratio = torch.exp(log_probs - log_probs_old)
    surr1 = ratio * advs
    surr2 = torch.clamp(ratio, 1 - eps, 1 + eps) * advs
    loss = -torch.min(surr1, surr2)
    loss = ((loss * completion_mask).sum(dim=-1) / max_len).mean()

    # Logging: Compute clipping stats
    with torch.inference_mode():
        B, G = rewards.shape
        adv_flat = (rewards - rewards.mean(dim=1, keepdim=True)).reshape(B * G, 1)
        negative_adv = adv_flat < 0
        positive_adv = adv_flat > 0
        valid_tokens = completion_mask
        denom_per_seq = valid_tokens.sum(dim=1).clamp(min=1)
        clipped_low = (ratio < (1.0 - eps)) & negative_adv
        clipped_high = (ratio > (1.0 + eps)) & positive_adv
        clipped_region = clipped_low | clipped_high
        clipped_low = clipped_low & valid_tokens
        clipped_high = clipped_high & valid_tokens
        clipped_region = clipped_region & valid_tokens
        low_frac = clipped_low.sum(dim=1).float() / denom_per_seq
        high_frac = clipped_high.sum(dim=1).float() / denom_per_seq
        region_frac = clipped_region.sum(dim=1).float() / denom_per_seq
        stats = {
            "low_mean": low_frac.mean().item(),
            "low_min": low_frac.min().item() if low_frac.numel() > 0 else 0.0,
            "high_mean": high_frac.mean().item(),
            "high_max": high_frac.max().item() if high_frac.numel() > 0 else 0.0,
            "region_mean": region_frac.mean().item(),
        }
    return loss, stats