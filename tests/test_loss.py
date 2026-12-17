def test_suffix_preserves_causal_loss_and_gradients():
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from lab.train import suffix_inputs

    torch.manual_seed(207)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            use_cache=False,
        )
    )
    inputs = dict(
        input_ids=torch.tensor([[2, 3, 4, 5, 6], [2, 4, 6, 1, 0]]),
        attention_mask=torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]]),
        labels=torch.tensor([[-100, -100, -100, 5, 6], [-100, -100, 6, 1, -100]]),
    )
    full = model(**inputs).loss
    full.backward()
    reference = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    trimmed = model(**suffix_inputs(inputs)).loss
    trimmed.backward()
    torch.testing.assert_close(trimmed, full)
    for p, expected in zip(model.parameters(), reference, strict=True):
        torch.testing.assert_close(p.grad, expected)
