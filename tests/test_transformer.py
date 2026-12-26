import torch

from src.model import CausalSelfAttention, ModelConfig, TransformerLM


def small_config():
    return ModelConfig(vocab_size=41, block_size=12, n_layer=2, n_head=4, n_embd=32, dropout=0.0)


def test_model_creation_and_random_initialization():
    torch.manual_seed(17)
    first = TransformerLM(small_config())
    torch.manual_seed(29)
    second = TransformerLM(small_config())
    assert first.parameter_count() > 0
    assert not torch.equal(first.token_embedding.weight, second.token_embedding.weight)
    assert first.token_embedding.weight.std().item() > 0


def test_output_and_loss_shapes():
    model = TransformerLM(small_config())
    input_ids = torch.randint(0, 41, (3, 7))
    logits, loss = model(input_ids, input_ids)
    assert logits.shape == (3, 7, 41)
    assert loss is not None and loss.ndim == 0


def test_causal_mask_blocks_future_positions():
    attention = CausalSelfAttention(small_config())
    mask = attention.causal_mask
    assert mask.shape == (12, 12)
    assert not mask.diagonal().any()
    assert mask[0, 1] and mask[3, 8]
    assert not mask[8, 3]


def test_parameter_count_matches_config_formula():
    config = small_config()
    model = TransformerLM(config)
    assert model.parameter_count() == config.parameter_count()


def test_config_json_and_no_pretrained_loading_path():
    config = ModelConfig.from_json("configs/model_test.json")
    model = TransformerLM(config)
    assert model.config == config
    assert not hasattr(model, "from_pretrained")
    assert not hasattr(model, "pretrained_model_name_or_path")
