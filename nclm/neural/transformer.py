"""Unified NCLM Transformer prototype with text and visual input pathways.

Both modalities feed one shared decoder-only Transformer backbone. Text
continues to use byte-token embeddings; images are patch-embedded into the
same hidden representation before entering the shared Transformer blocks.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover - depends on optional installation
    raise ImportError(
        "The NCLM neural core requires the optional PyTorch dependency. "
        "Install it with `python -m pip install -e '.[neural]'` on a supported "
        "platform, then run `python scripts/check_neural_backend.py`. "
        "PyTorch installation in Termux/Android is not guaranteed."
    ) from exc


@dataclass(frozen=True)
class TransformerConfig:
    """Validated dimensions and runtime settings for the NCLM prototype."""

    vocab_size: int = 259
    hidden_size: int = 128
    num_layers: int = 4
    num_attention_heads: int = 4
    head_dimension: int = 32
    feed_forward_hidden_size: int = 512
    context_length: int = 128
    modality_embedding_count: int = 4
    dropout: float = 0.1
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    pad_token_id: int = 256
    architecture_version: str = "0.2.0"
    model_lineage: str = "nclm_unified"

    def __post_init__(self) -> None:
        integer_fields = {
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "num_attention_heads": self.num_attention_heads,
            "head_dimension": self.head_dimension,
            "feed_forward_hidden_size": self.feed_forward_hidden_size,
            "context_length": self.context_length,
            "modality_embedding_count": self.modality_embedding_count,
        }
        for name, value in integer_fields.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.hidden_size != self.num_attention_heads * self.head_dimension:
            raise ValueError(
                "hidden_size must equal num_attention_heads * head_dimension"
            )
        if self.head_dimension % 2:
            raise ValueError("head_dimension must be even for rotary embeddings")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")
        if self.rms_norm_eps <= 0 or not math.isfinite(self.rms_norm_eps):
            raise ValueError("rms_norm_eps must be a finite positive number")
        if self.rope_theta <= 0 or not math.isfinite(self.rope_theta):
            raise ValueError("rope_theta must be a finite positive number")
        if not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError("pad_token_id must be inside the vocabulary")
        if self.model_lineage != "nclm_unified":
            raise ValueError("NCLM models must use the nclm_unified lineage")

    @classmethod
    def from_json(cls, path: str | Path) -> "TransformerConfig":
        """Load dimensions from an NCLM architecture JSON configuration."""
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"NCLM model configuration not found: {source}")
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read NCLM model configuration: {source}") from exc

        architecture: dict[str, Any] = payload.get("architecture", {})
        if not architecture:
            raise ValueError("Configuration is missing the architecture section")
        tokenizer = architecture.get("tokenizer", {})
        feed_forward = architecture.get("feed_forward", {})
        training = payload.get("training", {})
        config = cls(
            vocab_size=int(tokenizer.get("vocab_size", 259)),
            hidden_size=int(architecture.get("hidden_size", 128)),
            num_layers=int(architecture.get("num_layers", 4)),
            num_attention_heads=int(architecture.get("num_attention_heads", 4)),
            head_dimension=int(architecture.get("head_dimension", 32)),
            feed_forward_hidden_size=int(feed_forward.get("hidden_size", 512)),
            context_length=int(architecture.get("context_length", 128)),
            modality_embedding_count=int(
                architecture.get("modality_embedding_count", 4)
            ),
            dropout=float(training.get("dropout", 0.1)),
            rms_norm_eps=float(architecture.get("rms_norm_eps", 1e-6)),
            rope_theta=float(architecture.get("rope_theta", 10000.0)),
            pad_token_id=int(tokenizer.get("special_tokens", {}).get("PAD", 256)),
            architecture_version=str(
                architecture.get("architecture_version", "0.2.0")
            ),
            model_lineage=str(architecture.get("model_lineage", "nclm_unified")),
        )
        if architecture.get("one_unified_model") is not True:
            raise ValueError("Configuration must declare one_unified_model=true")
        if architecture.get("one_shared_backbone") is not True:
            raise ValueError("Configuration must declare one_shared_backbone=true")
        active_modalities = architecture.get("active_modalities", ["text"])
        if not isinstance(active_modalities, list) or not set(active_modalities).issubset({"text", "image"}):
            raise ValueError("active_modalities may contain only text and image")
        return config


class RMSNorm(nn.Module):
    """Root-mean-square normalization with a learned scale."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, hidden_states: Tensor) -> Tensor:
        input_dtype = hidden_states.dtype
        variance = hidden_states.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = hidden_states.float() * torch.rsqrt(variance + self.eps)
        return (normalized * self.weight.float()).to(dtype=input_dtype)


class RotaryEmbedding(nn.Module):
    """Apply split-half rotary position embeddings to query and key tensors."""

    def __init__(self, head_dimension: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dimension % 2:
            raise ValueError("RoPE requires an even head dimension")
        inverse_frequencies = 1.0 / (
            theta ** (
                torch.arange(0, head_dimension, 2, dtype=torch.float32)
                / head_dimension
            )
        )
        self.register_buffer("inverse_frequencies", inverse_frequencies, persistent=False)

    @staticmethod
    def _rotate_half(values: Tensor) -> Tensor:
        first_half, second_half = values.chunk(2, dim=-1)
        return torch.cat((-second_half, first_half), dim=-1)

    def forward(self, query: Tensor, key: Tensor) -> tuple[Tensor, Tensor]:
        sequence_length = query.shape[-2]
        positions = torch.arange(
            sequence_length, device=query.device, dtype=torch.float32
        )
        frequencies = torch.outer(positions, self.inverse_frequencies.float())
        angles = torch.cat((frequencies, frequencies), dim=-1)
        cosine = angles.cos()[None, None, :, :].to(dtype=query.dtype)
        sine = angles.sin()[None, None, :, :].to(dtype=query.dtype)
        query = query * cosine + self._rotate_half(query) * sine
        key = key * cosine + self._rotate_half(key) * sine
        return query, key


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention that cannot read future or padded key tokens."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        width = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dimension = config.head_dimension
        self.q_proj = nn.Linear(width, width, bias=True)
        self.k_proj = nn.Linear(width, width, bias=True)
        self.v_proj = nn.Linear(width, width, bias=True)
        self.o_proj = nn.Linear(width, width, bias=True)
        self.rope = RotaryEmbedding(config.head_dimension, config.rope_theta)
        self.attention_dropout = nn.Dropout(config.dropout)
        self.residual_dropout = nn.Dropout(config.dropout)

    def _split_heads(self, values: Tensor) -> Tensor:
        batch_size, sequence_length, _ = values.shape
        return values.view(
            batch_size, sequence_length, self.num_heads, self.head_dimension
        ).transpose(1, 2)

    def forward(self, hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
        batch_size, sequence_length, _ = hidden_states.shape
        query = self._split_heads(self.q_proj(hidden_states))
        key = self._split_heads(self.k_proj(hidden_states))
        value = self._split_heads(self.v_proj(hidden_states))
        query, key = self.rope(query, key)

        # Compute scores in float32 for stable softmax, including low-precision runs.
        scores = torch.matmul(query.float(), key.float().transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dimension)

        causal_mask = torch.ones(
            sequence_length,
            sequence_length,
            dtype=torch.bool,
            device=hidden_states.device,
        ).tril()
        key_mask = attention_mask[:, None, None, :]
        allowed = causal_mask[None, None, :, :] & key_mask

        # A padded query row may have no valid keys. Permit its own diagonal only;
        # padded positions are still excluded as keys for every real query.
        empty_rows = ~allowed.any(dim=-1, keepdim=True)
        diagonal = torch.eye(
            sequence_length, dtype=torch.bool, device=hidden_states.device
        )[None, None, :, :]
        allowed = allowed | (empty_rows & diagonal)

        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        probabilities = torch.softmax(scores, dim=-1).to(dtype=value.dtype)
        probabilities = self.attention_dropout(probabilities)
        context = torch.matmul(probabilities, value)
        context = context.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, self.num_heads * self.head_dimension
        )
        return self.residual_dropout(self.o_proj(context))


class SwiGLU(nn.Module):
    """Gated feed-forward network used in each shared Transformer block."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        width = config.hidden_size
        inner = config.feed_forward_hidden_size
        self.gate_proj = nn.Linear(width, inner, bias=True)
        self.up_proj = nn.Linear(width, inner, bias=True)
        self.down_proj = nn.Linear(inner, width, bias=True)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden_states: Tensor) -> Tensor:
        gated = F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        return self.down_proj(self.dropout(gated))


class TransformerBlock(nn.Module):
    """Pre-normalized attention + SwiGLU residual block."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.input_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attention = CausalSelfAttention(config)
        self.post_attention_norm = RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.feed_forward = SwiGLU(config)
        self.residual_dropout = nn.Dropout(config.dropout)

    def forward(self, hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
        hidden_states = hidden_states + self.attention(
            self.input_norm(hidden_states), attention_mask
        )
        hidden_states = hidden_states + self.residual_dropout(
            self.feed_forward(self.post_attention_norm(hidden_states))
        )
        return hidden_states


class NCLMUnifiedTransformer(nn.Module):
    """One shared Transformer with text and visual input pathways.

    The visual pathway projects image patches into the same hidden size and
    passes them through the exact same Transformer blocks as text. A visual
    classification head reads a final query token attending to all image
    patches. This is an internal modality pathway, not a second model.
    """

    architecture_name = "nclm_unified_decoder_transformer_prototype"

    def __init__(self, config: TransformerConfig | None = None) -> None:
        super().__init__()
        self.config = config or TransformerConfig()
        self.token_embeddings = nn.Embedding(
            self.config.vocab_size,
            self.config.hidden_size,
            padding_idx=self.config.pad_token_id,
        )
        self.modality_embeddings = nn.Embedding(
            self.config.modality_embedding_count, self.config.hidden_size
        )
        self.layers = nn.ModuleList(
            [TransformerBlock(self.config) for _ in range(self.config.num_layers)]
        )
        self.final_norm = RMSNorm(
            self.config.hidden_size, self.config.rms_norm_eps
        )
        # Initialize the original shared/text pathway before creating visual
        # modules. This preserves the exact seeded initialization sequence of
        # prior NCLM versions, supporting reproducible legacy experiments.
        self._initialize_parameters()
        if self.config.modality_embedding_count < 2:
            raise ValueError("visual input requires at least two modality embedding slots")
        # 28x28 EMNIST images become 7x7 patch tokens. The learned query token
        # is appended after the patches so causal attention can aggregate all
        # visual evidence using the existing shared decoder blocks.
        self.visual_patch_embedding = nn.Conv2d(
            1, self.config.hidden_size, kernel_size=4, stride=4, bias=True
        )
        self.visual_class_token = nn.Parameter(
            torch.empty(1, 1, self.config.hidden_size)
        )
        self.visual_classifier = nn.Linear(self.config.hidden_size, 52)
        nn.init.normal_(self.visual_class_token, mean=0.0, std=0.02)
        nn.init.normal_(self.visual_classifier.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.visual_classifier.bias)

    def _initialize_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.token_embeddings.weight[self.config.pad_token_id].zero_()

    def parameters(self, recurse: bool = True):
        """Yield the legacy text/core parameters for backward-compatible optimizers.

        Text-model checkpoints store optimizer slots for the original text pathway.
        Keeping this default iterator stable permits exact old optimizer-state
        restoration. Visual-phase optimizers must opt in via ``all_parameters``.
        All parameters, including visual ones, remain registered and serialized.
        """
        return (
            parameter
            for name, parameter in super().named_parameters(recurse=recurse)
            if not name.startswith("visual_")
        )

    def all_parameters(self):
        """Yield every trainable parameter across the unified model's modalities."""
        return super().parameters()

    @property
    def parameter_count(self) -> int:
        """Legacy-compatible count of the original shared/text core parameters."""
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    @property
    def visual_parameter_count(self) -> int:
        """Trainable parameters introduced by the internal visual pathway."""
        return sum(
            parameter.numel()
            for name, parameter in super().named_parameters()
            if parameter.requires_grad and name.startswith("visual_")
        )

    @property
    def total_parameter_count(self) -> int:
        """Total unique trainable parameters across all active modalities."""
        return sum(parameter.numel() for parameter in self.all_parameters() if parameter.requires_grad)

    def _validate_inputs(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None,
        modality_ids: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if not isinstance(input_ids, Tensor):
            raise TypeError("input_ids must be a torch.Tensor")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        batch_size, sequence_length = input_ids.shape
        if batch_size <= 0 or sequence_length <= 0:
            raise ValueError("input_ids must have a non-empty batch and sequence")
        if sequence_length > self.config.context_length:
            raise ValueError(
                f"sequence length {sequence_length} exceeds context length "
                f"{self.config.context_length}"
            )
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must use torch.int64 / torch.long")
        if torch.any(input_ids < 0).item() or torch.any(
            input_ids >= self.config.vocab_size
        ).item():
            raise ValueError(
                f"input_ids must be in the range [0, {self.config.vocab_size - 1}]"
            )

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            if not isinstance(attention_mask, Tensor):
                raise TypeError("attention_mask must be a torch.Tensor")
            if tuple(attention_mask.shape) != tuple(input_ids.shape):
                raise ValueError("attention_mask must match input_ids shape")
            if attention_mask.device != input_ids.device:
                raise ValueError("attention_mask and input_ids must be on the same device")
            if attention_mask.dtype != torch.bool:
                if torch.any((attention_mask != 0) & (attention_mask != 1)).item():
                    raise ValueError("attention_mask values must be 0/1 or bool")
                attention_mask = attention_mask.to(dtype=torch.bool)
        if torch.any(~attention_mask.any(dim=1)).item():
            raise ValueError("each sequence must contain at least one non-padding token")

        if modality_ids is None:
            modality_ids = torch.zeros_like(input_ids)
        else:
            if not isinstance(modality_ids, Tensor):
                raise TypeError("modality_ids must be a torch.Tensor")
            if tuple(modality_ids.shape) != tuple(input_ids.shape):
                raise ValueError("modality_ids must match input_ids shape")
            if modality_ids.device != input_ids.device:
                raise ValueError("modality_ids and input_ids must be on the same device")
            if modality_ids.dtype != torch.long:
                raise TypeError("modality_ids must use torch.int64 / torch.long")
            if torch.any(modality_ids < 0).item() or torch.any(
                modality_ids >= self.config.modality_embedding_count
            ).item():
                raise ValueError(
                    "modality_ids contain an ID outside the configured modality range"
                )
        return input_ids, attention_mask, modality_ids

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        modality_ids: Tensor | None = None,
    ) -> Tensor:
        """Return next-token logits with shape `[batch, sequence, vocab_size]`."""
        input_ids, attention_mask, modality_ids = self._validate_inputs(
            input_ids, attention_mask, modality_ids
        )
        hidden_states = (
            self.token_embeddings(input_ids) + self.modality_embeddings(modality_ids)
        )
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask)
        hidden_states = self.final_norm(hidden_states)

        # The text output projection is tied directly to the input embedding weight.
        return F.linear(hidden_states, self.token_embeddings.weight)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Load current or legacy text-only unified checkpoints.

        Older text-model checkpoints have no ``visual_*`` keys. They remain
        compatible: their shared text weights are restored and only the newly
        introduced visual pathway retains its fresh initialization. Missing
        or unexpected non-visual keys still fail under strict loading.
        """
        try:
            result = super().load_state_dict(state_dict, strict=False, assign=assign)
        except TypeError:  # PyTorch versions before the ``assign`` argument
            result = super().load_state_dict(state_dict, strict=False)
        missing_non_visual = [key for key in result.missing_keys if not key.startswith("visual_")]
        unexpected = list(result.unexpected_keys)
        if strict and (missing_non_visual or unexpected):
            details = []
            if missing_non_visual:
                details.append(f"missing keys: {missing_non_visual}")
            if unexpected:
                details.append(f"unexpected keys: {unexpected}")
            raise RuntimeError("Error(s) in loading state_dict: " + "; ".join(details))
        if strict:
            return type(result)([], [])
        return result

    def forward_visual(self, images: Tensor) -> Tensor:
        """Return 52-way visual logits for grayscale ``[B, 1, 28, 28]`` images.

        Pixel values must be finite floats in [0, 1], with dark ink represented
        by 0 and the background by 1. A ``[B, 28, 28]`` tensor is also accepted.
        """
        if not isinstance(images, Tensor):
            raise TypeError("images must be a torch.Tensor")
        if images.ndim == 3:
            images = images.unsqueeze(1)
        if images.ndim != 4 or tuple(images.shape[1:]) != (1, 28, 28):
            raise ValueError("images must have shape [batch, 1, 28, 28] or [batch, 28, 28]")
        if images.shape[0] <= 0:
            raise ValueError("images batch must not be empty")
        if not images.is_floating_point():
            images = images.float()
        if not torch.isfinite(images).all().item():
            raise ValueError("images must contain only finite pixel values")
        if torch.any(images < 0).item() or torch.any(images > 1).item():
            raise ValueError("image pixel values must be normalized to [0, 1]")
        patch_tokens = self.visual_patch_embedding(images).flatten(2).transpose(1, 2)
        batch_size = images.shape[0]
        query_token = self.visual_class_token.expand(batch_size, -1, -1)
        hidden_states = torch.cat((patch_tokens, query_token), dim=1)
        modality_ids = torch.ones(
            hidden_states.shape[:2], dtype=torch.long, device=hidden_states.device
        )
        hidden_states = hidden_states + self.modality_embeddings(modality_ids)
        attention_mask = torch.ones(
            hidden_states.shape[:2], dtype=torch.bool, device=hidden_states.device
        )
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask)
        representation = self.final_norm(hidden_states[:, -1, :])
        return self.visual_classifier(representation)

    def config_dict(self) -> dict[str, Any]:
        """Return serializable model configuration metadata."""
        return {
            "architecture_name": self.architecture_name,
            "architecture_version": self.config.architecture_version,
            "model_lineage": self.config.model_lineage,
            "one_unified_model": True,
            "one_shared_backbone": True,
            "active_modalities": ["text", "image"],
            "visual_input": {
                "image_shape": [1, 28, 28],
                "patch_size": 4,
                "class_count": 52,
                "shared_backbone": True,
            },
            "vocab_size": self.config.vocab_size,
            "hidden_size": self.config.hidden_size,
            "num_layers": self.config.num_layers,
            "num_attention_heads": self.config.num_attention_heads,
            "head_dimension": self.config.head_dimension,
            "feed_forward_hidden_size": self.config.feed_forward_hidden_size,
            "context_length": self.config.context_length,
            "modality_embedding_count": self.config.modality_embedding_count,
            "dropout": self.config.dropout,
            "parameter_count": self.parameter_count,
            "visual_parameter_count": self.visual_parameter_count,
            "total_parameter_count": self.total_parameter_count,
            "output_embeddings_tied": True,
        }


def next_token_loss(
    logits: Tensor,
    input_ids: Tensor,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """Calculate shifted causal-LM cross-entropy, ignoring padded targets.

    For token sequence [BOS, a, b, EOS], logits at positions [0, 1, 2]
    are trained against targets [a, b, EOS].
    """
    if logits.ndim != 3:
        raise ValueError("logits must have shape [batch, sequence, vocabulary]")
    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape [batch, sequence]")
    if tuple(logits.shape[:2]) != tuple(input_ids.shape):
        raise ValueError("logits and input_ids batch/sequence dimensions must match")
    if logits.shape[1] < 2:
        raise ValueError("at least two tokens are required to calculate next-token loss")
    if logits.shape[2] <= 0:
        raise ValueError("logits vocabulary dimension must be positive")

    targets = input_ids[:, 1:].contiguous()
    if attention_mask is not None:
        if tuple(attention_mask.shape) != tuple(input_ids.shape):
            raise ValueError("attention_mask must match input_ids shape")
        valid_targets = attention_mask[:, 1:].to(dtype=torch.bool)
        targets = targets.masked_fill(~valid_targets, -100)
    if not torch.any(targets != -100).item():
        raise ValueError("no valid next-token targets remain after padding is ignored")

    shifted_logits = logits[:, :-1, :].contiguous()
    return F.cross_entropy(
        shifted_logits.view(-1, shifted_logits.shape[-1]),
        targets.view(-1),
        ignore_index=-100,
    )


__all__ = [
    "TransformerConfig",
    "RMSNorm",
    "RotaryEmbedding",
    "CausalSelfAttention",
    "SwiGLU",
    "TransformerBlock",
    "NCLMUnifiedTransformer",
    "next_token_loss",
]
