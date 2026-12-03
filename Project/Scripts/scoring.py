"""
Answer-letter scoring for multiple-choice questions with a causal (chat) language model.

For question x with choices c_1..c_K, the prompt is the chat template applied to one user
message (data.prompt_text) followed by the assistant generation prompt. The model's next-token
distribution at the end of that prompt is restricted to the answer letters:

    p_theta(c_k | x) = exp(z_k) / sum_{j <= K} exp(z_j),    z_k = h(x)' w_{L_k},

where h(x) is the final-layer hidden state (after the last norm) at the last prompt token,
w_t is row t of the output (LM-head) matrix and L_k is the token id of letter k. Only the
label-token rows are multiplied, not the full ~152K vocabulary; the result equals the full
softmax restricted to those tokens and renormalised over the K valid letters.

Sequences are right-padded, so position ids start at 0 for every sequence and the last real
token is at index (number of real tokens - 1).
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch

from data import LETTERS, MCItem, prompt_text


# ---------------------------------------------------------------- prompts and label tokens


def build_prompt(tokenizer, item: MCItem) -> str:
    """Chat-formatted prompt ending with the assistant generation prompt."""
    messages = [{"role": "user", "content": prompt_text(item)}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def label_token_ids(tokenizer, n_letters: int = len(LETTERS)) -> list[int]:
    """Token id of each answer letter, checking that every letter is exactly one token and that
    the ids are distinct."""
    ids = []
    for letter in LETTERS[:n_letters]:
        enc = tokenizer.encode(letter, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"label {letter!r} encodes to {len(enc)} tokens: {enc}")
        ids.append(enc[0])
    if len(set(ids)) != len(ids):
        raise ValueError(f"label tokens are not distinct: {ids}")
    return ids


def check_label_tokenization_in_context(tokenizer, item: MCItem, label_ids: list[int]) -> None:
    """Check that appending each valid letter to the prompt appends exactly its label token, so the
    scored next token is the letter as the model would generate it (no merge with the prompt)."""
    prompt = build_prompt(tokenizer, item)
    base = tokenizer.encode(prompt, add_special_tokens=False)
    for k in range(len(item.choices)):
        full = tokenizer.encode(prompt + LETTERS[k], add_special_tokens=False)
        if full[:-1] != base or full[-1] != label_ids[k]:
            raise ValueError(f"letter {LETTERS[k]!r} does not tokenize as one token after the prompt")


def template_fingerprint(tokenizer) -> str:
    """Short hash of the chat template, saved with results so prompt changes are visible."""
    return hashlib.sha256(str(tokenizer.chat_template).encode("utf-8")).hexdigest()[:16]


def encode_items(tokenizer, items: list[MCItem], device=None) -> dict:
    """Right-padded token tensors for a batch of items, with the number of choices and labels."""
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    enc = tokenizer([build_prompt(tokenizer, it) for it in items], add_special_tokens=False,
                    padding=True, return_tensors="pt")
    out = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
           "n_choices": torch.tensor([len(it.choices) for it in items]),
           "labels": torch.tensor([it.label for it in items])}
    return {k: v.to(device) for k, v in out.items()} if device is not None else out


# ---------------------------------------------------------------- forward pass


def decoder_and_head(model):
    """The transformer body (returns last_hidden_state after the final norm) and the LM head.
    Works for plain Hugging Face causal LMs and for PEFT-wrapped ones."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    decoder = base.get_decoder() if hasattr(base, "get_decoder") else base.model
    return decoder, base.get_output_embeddings()


def last_hidden(model, input_ids, attention_mask) -> torch.Tensor:
    """(B, d) final-layer hidden state at the last real token of each right-padded sequence."""
    decoder, _ = decoder_and_head(model)
    h = decoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    last = attention_mask.sum(dim=1) - 1
    return h[torch.arange(h.shape[0], device=h.device), last]


def label_logits_from_hidden(h: torch.Tensor, head, label_ids) -> torch.Tensor:
    """(B, L) logits of the label tokens only, computed in float32: z = h W[label_ids]' (+ bias)."""
    ids = torch.as_tensor(label_ids, device=h.device)
    z = h.float() @ head.weight[ids].float().T
    if getattr(head, "bias", None) is not None:
        z = z + head.bias[ids].float()
    return z


def choice_logprobs(label_logits: torch.Tensor, n_choices: torch.Tensor) -> torch.Tensor:
    """Log-probabilities over each question's valid letters; invalid letters get -inf."""
    k = torch.arange(label_logits.shape[1], device=label_logits.device)
    valid = k[None, :] < n_choices[:, None]
    return torch.log_softmax(label_logits.masked_fill(~valid, float("-inf")), dim=-1)


def forward_choice_logprobs(model, batch: dict, label_ids, return_hidden: bool = False):
    """Differentiable (B, K) choice log-probabilities for an encoded batch (K = len(label_ids));
    used for training as well as scoring."""
    _, head = decoder_and_head(model)
    h = last_hidden(model, batch["input_ids"], batch["attention_mask"])
    lp = choice_logprobs(label_logits_from_hidden(h, head, label_ids), batch["n_choices"])
    return (lp, h) if return_hidden else lp


@torch.no_grad()
def score_items(model, tokenizer, items: list[MCItem], label_ids=None, batch_size: int = 16,
                return_features: bool = False) -> dict:
    """
    Choice probabilities for every item, batched in order of prompt length (less padding) and
    returned in the original order.

    Returns probs (n, K) with zeros for letters beyond a question's choices, labels (n,),
    n_choices (n,), the number of prompt tokens per item and, if return_features, the (n, d)
    float32 last-token hidden states for the Bayesian last-layer study.
    """
    model.eval()
    device = next(model.parameters()).device
    k_max = max(len(it.choices) for it in items)
    label_ids = label_token_ids(tokenizer, k_max) if label_ids is None else list(label_ids)[:k_max]
    lengths = [len(tokenizer.encode(build_prompt(tokenizer, it), add_special_tokens=False))
               for it in items]
    order = np.argsort(lengths, kind="stable")

    probs = np.zeros((len(items), k_max))
    feats = None
    for start in range(0, len(items), batch_size):
        idx = order[start:start + batch_size]
        batch = encode_items(tokenizer, [items[i] for i in idx], device)
        lp, h = forward_choice_logprobs(model, batch, label_ids, return_hidden=True)
        probs[idx] = lp.exp().cpu().numpy()
        if return_features:
            if feats is None:
                feats = np.zeros((len(items), h.shape[1]), dtype=np.float32)
            feats[idx] = h.float().cpu().numpy()

    out = {"probs": probs, "labels": np.array([it.label for it in items]),
           "n_choices": np.array([len(it.choices) for it in items]),
           "n_tokens": np.array(lengths), "label_ids": label_ids}
    if return_features:
        out["features"] = feats
    return out
