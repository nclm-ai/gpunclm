"""Behavior and contract tests for the Stage B v0.2 unified neural core."""
from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from nclm.neural.tokenizer import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    ByteTokenizer,
)
from nclm.neural.transformer import (
    NCLMUnifiedTransformer,
    TransformerConfig,
    next_token_loss,
)


ROOT = Path(__file__).parents[1]
CONFIG_V01 = ROOT / "configs" / "stage_b_v0_1.json"
CONFIG_V02 = ROOT / "configs" / "stage_b_v0_2.json"


@pytest.fixture()
def small_config() -> TransformerConfig:
    return TransformerConfig(
        vocab_size=259,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        head_dimension=8,
        feed_forward_hidden_size=64,
        context_length=32,
        modality_embedding_count=4,
        dropout=0.0,
        pad_token_id=PAD_TOKEN_ID,
    )


def test_stage_b_configs_load_into_model_config() -> None:
    old_spec = TransformerConfig.from_json(CONFIG_V01)
    new_spec = TransformerConfig.from_json(CONFIG_V02)
    assert old_spec.hidden_size == new_spec.hidden_size == 128
    assert old_spec.num_layers == new_spec.num_layers == 4
    assert new_spec.architecture_version == "0.2.0"


def test_byte_tokenizer_round_trips_unicode_text() -> None:
    tokenizer = ByteTokenizer()
    source = "NCLM Sinhala: සිංහල"
    ids = tokenizer.encode(source)
    assert ids[0] == BOS_TOKEN_ID
    assert ids[-1] == EOS_TOKEN_ID
    assert all(0 <= item <= 258 for item in ids)
    assert tokenizer.decode(ids) == source
    assert tokenizer.encode("", add_bos=False, add_eos=False) == []


def test_byte_tokenizer_rejects_invalid_token_ids() -> None:
    tokenizer = ByteTokenizer()
    with pytest.raises(ValueError, match="outside the vocabulary"):
        tokenizer.decode([259])
    with pytest.raises(TypeError, match="integers"):
        tokenizer.decode([True])


def test_forward_returns_expected_logits_and_parameter_count(
    small_config: TransformerConfig,
) -> None:
    torch.manual_seed(42)
    model = NCLMUnifiedTransformer(small_config).eval()
    input_ids = torch.tensor([[BOS_TOKEN_ID, 72, 105, EOS_TOKEN_ID]])
    logits = model(input_ids)

    assert logits.shape == (1, 4, 259)
    assert torch.isfinite(logits).all()
    assert model.parameter_count == sum(
        parameter.numel() for parameter in model.parameters()
        if parameter.requires_grad
    )
    assert model.config_dict()["one_unified_model"] is True
    assert model.config_dict()["one_shared_backbone"] is True
    assert model.config_dict()["output_embeddings_tied"] is True


def test_default_prototype_parameter_count_matches_v01_design() -> None:
    model = NCLMUnifiedTransformer(TransformerConfig.from_json(CONFIG_V02))
    assert model.parameter_count == 1_090_048


def test_text_output_projection_uses_the_input_embedding_weight(
    small_config: TransformerConfig,
) -> None:
    model = NCLMUnifiedTransformer(small_config).eval()
    captured: dict[str, torch.Tensor] = {}

    def capture_final_hidden(_module, _inputs, output):
        captured["hidden"] = output

    hook = model.final_norm.register_forward_hook(capture_final_hidden)
    input_ids = torch.tensor([[BOS_TOKEN_ID, 72, EOS_TOKEN_ID]])
    try:
        logits = model(input_ids)
    finally:
        hook.remove()

    expected = torch.nn.functional.linear(
        captured["hidden"], model.token_embeddings.weight
    )
    assert torch.allclose(logits, expected, atol=1e-7, rtol=1e-7)
    assert not any(name.startswith("lm_head") for name, _ in model.named_parameters())


def test_future_tokens_cannot_change_earlier_logits(
    small_config: TransformerConfig,
) -> None:
    torch.manual_seed(7)
    model = NCLMUnifiedTransformer(small_config).eval()
    original = torch.tensor([[BOS_TOKEN_ID, 10, 11, 12, 13]])
    changed_future = original.clone()
    changed_future[0, 4] = 99

    with torch.no_grad():
        logits_a = model(original)
        logits_b = model(changed_future)

    assert torch.allclose(logits_a[:, :4], logits_b[:, :4], atol=1e-6, rtol=1e-6)


def test_padding_does_not_change_valid_prefix_logits(
    small_config: TransformerConfig,
) -> None:
    torch.manual_seed(11)
    model = NCLMUnifiedTransformer(small_config).eval()
    short_ids = torch.tensor([[BOS_TOKEN_ID, 65, 66]])
    padded_ids = torch.tensor([[BOS_TOKEN_ID, 65, 66, PAD_TOKEN_ID, PAD_TOKEN_ID]])
    padded_mask = torch.tensor([[1, 1, 1, 0, 0]])

    with torch.no_grad():
        short_logits = model(short_ids)
        padded_logits = model(padded_ids, attention_mask=padded_mask)

    assert torch.allclose(
        short_logits, padded_logits[:, :3], atol=1e-6, rtol=1e-6
    )


def test_backward_pass_produces_finite_gradients(
    small_config: TransformerConfig,
) -> None:
    torch.manual_seed(13)
    model = NCLMUnifiedTransformer(small_config).train()
    input_ids = torch.tensor([
        [BOS_TOKEN_ID, 72, 105, EOS_TOKEN_ID, PAD_TOKEN_ID],
        [BOS_TOKEN_ID, 78, 67, 76, EOS_TOKEN_ID],
    ])
    attention_mask = input_ids.ne(PAD_TOKEN_ID)
    logits = model(input_ids, attention_mask=attention_mask)
    loss = next_token_loss(logits, input_ids, attention_mask)
    loss.backward()

    assert torch.isfinite(loss)
    checked = [
        model.token_embeddings.weight.grad,
        model.layers[0].attention.q_proj.weight.grad,
        model.layers[0].feed_forward.down_proj.weight.grad,
    ]
    assert all(grad is not None for grad in checked)
    assert all(torch.isfinite(grad).all() for grad in checked)
    assert all(torch.count_nonzero(grad).item() > 0 for grad in checked)


def test_next_token_loss_ignores_padding_targets(
    small_config: TransformerConfig,
) -> None:
    model = NCLMUnifiedTransformer(small_config).eval()
    input_ids = torch.tensor([[BOS_TOKEN_ID, 5, EOS_TOKEN_ID, PAD_TOKEN_ID]])
    mask = input_ids.ne(PAD_TOKEN_ID)
    logits = model(input_ids, attention_mask=mask)
    loss = next_token_loss(logits, input_ids, mask)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_invalid_input_shapes_and_ranges_are_rejected(
    small_config: TransformerConfig,
) -> None:
    model = NCLMUnifiedTransformer(small_config)
    with pytest.raises(ValueError, match="shape"):
        model(torch.tensor([BOS_TOKEN_ID, EOS_TOKEN_ID]))
    with pytest.raises(ValueError, match="exceeds context length"):
        model(torch.ones((1, 33), dtype=torch.long))
    with pytest.raises(ValueError, match="range"):
        model(torch.tensor([[BOS_TOKEN_ID, 259]]))
    with pytest.raises(ValueError, match="match input_ids shape"):
        model(
            torch.tensor([[BOS_TOKEN_ID, EOS_TOKEN_ID]]),
            attention_mask=torch.tensor([[1]]),
        )
    with pytest.raises(ValueError, match="at least one non-padding"):
        model(
            torch.tensor([[PAD_TOKEN_ID, PAD_TOKEN_ID]]),
            attention_mask=torch.tensor([[0, 0]]),
        )


def test_invalid_modality_ids_are_rejected(
    small_config: TransformerConfig,
) -> None:
    model = NCLMUnifiedTransformer(small_config)
    tokens = torch.tensor([[BOS_TOKEN_ID, EOS_TOKEN_ID]])
    with pytest.raises(ValueError, match="modality range"):
        model(tokens, modality_ids=torch.tensor([[0, 4]]))


def test_model_can_run_in_eval_and_train_modes(
    small_config: TransformerConfig,
) -> None:
    model = NCLMUnifiedTransformer(small_config)
    tokens = torch.tensor([[BOS_TOKEN_ID, 4, EOS_TOKEN_ID]])
    model.eval()
    first = model(tokens)
    second = model(tokens)
    assert torch.allclose(first, second)
    model.train()
    third = model(tokens)
    assert third.shape == first.shape
