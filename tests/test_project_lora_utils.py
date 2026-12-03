from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from lora_utils import (add_lora, adapter_state, load_adapter_state, lora_params, member_seed,  # noqa: E402
                        read_adapter, read_draws, save_adapter, save_draws)


def tiny_qwen(dtype=torch.float32):
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    model = transformers.Qwen2ForCausalLM(cfg).to(dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def test__member_seed__given_replicates_and_members__are_distinct_and_member_zero_is_data_seed() -> None:
    # ACT
    seeds = {(s, m): member_seed(s, m) for s in range(3) for m in range(10)}

    # ASSERT
    assert len(set(seeds.values())) == len(seeds)
    assert all(seeds[(s, 0)] == s for s in range(3))


def test__add_lora__given_bfloat16_base__keeps_adapter_parameters_in_float32() -> None:
    # ARRANGE / ACT
    model = add_lora(tiny_qwen(torch.bfloat16), rank=4, alpha=8.0)

    # ASSERT
    params = lora_params(model)
    assert len(params) == 2 * 2 * 2           # 2 layers x (q_proj, v_proj) x (A, B)
    assert all(p.dtype == torch.float32 and p.requires_grad for p in params)


def test__save_adapter__given_state__round_trips_through_file(tmp_path) -> None:
    # ARRANGE
    model = add_lora(tiny_qwen(), seed=3)
    with torch.no_grad():
        for p in lora_params(model):
            p.normal_()
    state = adapter_state(model)

    # ACT
    save_adapter(tmp_path / "a", state, {"tag": "x"})
    loaded, meta = read_adapter(tmp_path / "a")
    fresh = add_lora(tiny_qwen(), seed=4)
    load_adapter_state(fresh, loaded)

    # ASSERT
    assert meta["tag"] == "x"
    for k, v in adapter_state(fresh).items():
        torch.testing.assert_close(v, state[k])


def test__save_draws__given_three_states__reads_back_in_order_with_prefix_limit(tmp_path) -> None:
    # ARRANGE
    model = add_lora(tiny_qwen())
    states = []
    for i in range(3):
        with torch.no_grad():
            for p in lora_params(model):
                p.fill_(float(i))
        states.append(adapter_state(model))

    # ACT
    save_draws(tmp_path, states)
    back = read_draws(tmp_path, max_draws=2)

    # ASSERT
    assert len(back) == 2
    assert all(float(v.flatten()[0]) == i for i, s in enumerate(back) for v in s.values())
