from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from data import make_item  # noqa: E402
from scoring import (  # noqa: E402
    check_label_tokenization_in_context,
    choice_logprobs,
    forward_choice_logprobs,
    label_token_ids,
)

LABEL_IDS = [5, 9, 11, 13, 17]
QWEN_TOKENIZER = "Qwen/Qwen2.5-0.5B-Instruct"   # same tokenizer as the 1.5B model


def tiny_qwen(tie: bool, seed: int = 0):
    """A two-layer Qwen2 model with random weights, small enough to run instantly on CPU."""
    torch.manual_seed(seed)
    cfg = transformers.Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                                   tie_word_embeddings=tie)
    return transformers.Qwen2ForCausalLM(cfg).eval()


def right_padded_batch(lengths, n_choices, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(20, 64, (len(lengths), max(lengths)), generator=g)
    mask = torch.zeros_like(ids)
    for i, n in enumerate(lengths):
        mask[i, :n] = 1
        ids[i, n:] = 0            # pad id; must not affect the scored positions
    return {"input_ids": ids, "attention_mask": mask, "n_choices": torch.tensor(n_choices)}


def qwen_tokenizer():
    try:
        return transformers.AutoTokenizer.from_pretrained(QWEN_TOKENIZER)
    except OSError as e:      # offline machine without a cached copy
        pytest.skip(f"Qwen tokenizer unavailable: {e}")


# ---------------------------------------------------------------- restricted-head scoring


@pytest.mark.parametrize("tie", [False, True])
def test__forward_choice_logprobs__given_tiny_model__equals_full_softmax_over_label_tokens(tie) -> None:
    # ARRANGE
    model = tiny_qwen(tie)
    batch = right_padded_batch([7, 4, 6], [4, 3, 5])

    # ACT
    with torch.no_grad():
        lp = forward_choice_logprobs(model, batch, LABEL_IDS)
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits

    # ASSERT: full-vocabulary logits at the last real token, restricted to the valid label tokens.
    for i, (n, k) in enumerate(zip([7, 4, 6], [4, 3, 5])):
        expected = torch.log_softmax(logits[i, n - 1, LABEL_IDS[:k]].float(), dim=-1)
        torch.testing.assert_close(lp[i, :k], expected, rtol=1e-5, atol=1e-5)
        assert torch.all(torch.isneginf(lp[i, k:]))


def test__forward_choice_logprobs__given_right_padding__matches_unpadded_sequence() -> None:
    # ARRANGE
    model = tiny_qwen(False)
    batch = right_padded_batch([8, 3], [4, 4])
    alone = {k: v[1:2, :3] if v.ndim == 2 else v[1:2] for k, v in batch.items()}

    # ACT
    with torch.no_grad():
        lp_batch = forward_choice_logprobs(model, batch, LABEL_IDS)
        lp_alone = forward_choice_logprobs(model, alone, LABEL_IDS)

    # ASSERT
    torch.testing.assert_close(lp_batch[1:2], lp_alone, rtol=1e-5, atol=1e-5)


def test__choice_logprobs__given_fewer_valid_choices__normalises_over_valid_only() -> None:
    # ARRANGE
    z = torch.tensor([[1.0, 2.0, 3.0, 50.0]])

    # ACT
    lp = choice_logprobs(z, torch.tensor([3]))

    # ASSERT
    torch.testing.assert_close(lp[0, :3].exp().sum(), torch.tensor(1.0))
    torch.testing.assert_close(lp[0, :3], torch.log_softmax(z[0, :3], dim=-1))
    assert torch.isneginf(lp[0, 3])


def test__forward_choice_logprobs__given_fresh_lora_adapter__equals_base_model() -> None:
    # ARRANGE: LoRA initialises B = 0, so the adapted model starts equal to the base model.
    peft = pytest.importorskip("peft")
    base = tiny_qwen(True)
    batch = right_padded_batch([5, 6], [4, 4])
    with torch.no_grad():
        expected = forward_choice_logprobs(base, batch, LABEL_IDS)
    cfg = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], lora_dropout=0.0)
    model = peft.get_peft_model(base, cfg)

    # ACT
    with torch.no_grad():
        lp = forward_choice_logprobs(model, batch, LABEL_IDS)

    # ASSERT
    torch.testing.assert_close(lp, expected)


def test__forward_choice_logprobs__given_lora_model__gradients_reach_adapter_only() -> None:
    # ARRANGE
    peft = pytest.importorskip("peft")
    model = peft.get_peft_model(tiny_qwen(True), peft.LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"]))
    batch = right_padded_batch([5, 6], [4, 4])

    # ACT
    lp = forward_choice_logprobs(model, batch, LABEL_IDS)
    (-lp[:, 0].mean()).backward()

    # ASSERT
    grads = {n: p.grad for n, p in model.named_parameters() if p.requires_grad}
    assert grads and all("lora_" in n for n in grads)
    assert any(g is not None and g.abs().sum() > 0 for g in grads.values())


# ---------------------------------------------------------------- label tokens (real tokenizer)


def test__label_token_ids__given_qwen_tokenizer__letters_are_distinct_single_tokens() -> None:
    # ARRANGE
    tok = qwen_tokenizer()

    # ACT
    ids = label_token_ids(tok, 5)

    # ASSERT
    assert len(set(ids)) == 5
    assert [tok.decode([i]) for i in ids] == list("ABCDE")


def test__check_label_tokenization_in_context__given_qwen_prompt__letter_is_appended_as_one_token() -> None:
    # ARRANGE
    tok = qwen_tokenizer()
    item = make_item("arc_easy", "q1", "Which gas do plants absorb?",
                     ["oxygen", "carbon dioxide", "nitrogen", "helium", "argon"], 1)

    # ACT / ASSERT (raises if any letter merges with the prompt or splits)
    check_label_tokenization_in_context(tok, item, label_token_ids(tok, 5))


def test__label_token_ids__given_letter_splitting_tokenizer__raises() -> None:
    # ARRANGE
    class SplitTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [1, 2]

    # ACT / ASSERT
    with pytest.raises(ValueError, match="encodes to 2 tokens"):
        label_token_ids(SplitTokenizer(), 4)
