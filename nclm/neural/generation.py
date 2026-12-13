"""Autoregressive text generation for the Stage B unified Transformer."""
from __future__ import annotations

import math
import torch

from nclm.neural.tokenizer import ByteTokenizer
from nclm.neural.transformer import NCLMUnifiedTransformer


@torch.no_grad()
def generate_text(
    model: NCLMUnifiedTransformer,
    prompt: str,
    *,
    max_new_tokens: int = 80,
    temperature: float = 0.0,
    top_k: int = 0,
    seed: int | None = None,
) -> str:
    """Generate continuation text; temperature=0 selects greedy decoding."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError("top_k must be a non-negative integer")
    if not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be a finite non-negative number")
    if temperature == 0 and top_k:
        raise ValueError("top_k is only used when temperature is greater than zero")

    tokenizer = ByteTokenizer()
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError("model vocabulary is incompatible with the byte tokenizer")
    device = next(model.parameters()).device
    generated = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    was_training = model.training
    model.eval()
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
    try:
        for _ in range(max_new_tokens):
            context = generated[-model.config.context_length:]
            input_ids = torch.tensor([context], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
            logits = model(input_ids, attention_mask=attention_mask)[0, -1].float()
            # PAD and BOS are control tokens, never valid generated text.
            logits[tokenizer.pad_token_id] = -torch.inf
            logits[tokenizer.bos_token_id] = -torch.inf
            if temperature == 0:
                next_id = int(torch.argmax(logits).item())
            else:
                logits = logits / float(temperature)
                if top_k:
                    k = min(top_k, logits.numel() - 2)
                    threshold = torch.topk(logits, k).values[-1]
                    logits[logits < threshold] = -torch.inf
                probabilities = torch.softmax(logits, dim=-1)
                next_id = int(torch.multinomial(probabilities, 1, generator=generator).item())
            if next_id == tokenizer.eos_token_id:
                break
            generated.append(next_id)
    finally:
        model.train(was_training)
    return tokenizer.decode(generated, skip_special_tokens=True)
