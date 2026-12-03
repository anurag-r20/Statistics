from __future__ import annotations

import pytest

from data import (
    arc_row_to_item,
    build_splits,
    choice_permutation,
    content_key,
    item_hash,
    items_from_manifest,
    make_item,
    manifest,
    obqa_row_to_item,
    prompt_text,
    rows_to_items,
    sciq_row_to_item,
)


def sciq_row(i: int) -> dict:
    return {"question": f"Question number {i}?", "correct_answer": f"right {i}",
            "distractor1": f"wrong a {i}", "distractor2": f"wrong b {i}", "distractor3": f"wrong c {i}",
            "support": "a support paragraph that must not appear"}


def synthetic_items(prefix: str, n: int, start: int = 0):
    return [make_item("sciq", f"{prefix}-{i}", f"Question number {i}?",
                      [f"right {i}", f"wrong a {i}", f"wrong b {i}", f"wrong c {i}"], 0)
            for i in range(start, start + n)]


def all_keys(items):
    return {content_key(it.question, it.choices) for it in items}


# ---------------------------------------------------------------- items


def test__choice_permutation__given_same_key__is_deterministic_permutation() -> None:
    # ARRANGE / ACT
    p1 = choice_permutation("sciq", "train-7", 4, seed=0)
    p2 = choice_permutation("sciq", "train-7", 4, seed=0)

    # ASSERT
    assert p1 == p2
    assert sorted(p1) == [0, 1, 2, 3]


def test__choice_permutation__given_different_seeds__changes_some_orders() -> None:
    # ARRANGE / ACT
    orders = [(choice_permutation("sciq", f"x-{i}", 4, 0), choice_permutation("sciq", f"x-{i}", 4, 1))
              for i in range(20)]

    # ASSERT: with 24 possible orders, all 20 coinciding by chance is essentially impossible.
    assert any(a != b for a, b in orders)


def test__make_item__given_correct_index__label_points_to_correct_text_after_shuffle() -> None:
    # ARRANGE
    choices = ["cat", "dog", "fish", "bird"]

    # ACT
    items = [make_item("arc_easy", f"q{i}", "Which?", choices, 2) for i in range(30)]

    # ASSERT: the correct text follows the label, and the permutation reproduces the order.
    for it in items:
        assert it.choices[it.label] == "fish"
        assert it.choices == tuple(choices[p] for p in it.perm)
    assert len({it.label for it in items}) > 1


def test__sciq_row_to_item__given_row__drops_support_and_keeps_four_choices() -> None:
    # ARRANGE
    row = sciq_row(3)

    # ACT
    item, why = sciq_row_to_item(row, "train", 3)

    # ASSERT
    assert why is None
    assert item.uid == "sciq/train-3"
    assert item.choices[item.label] == "right 3"
    assert len(item.choices) == 4
    assert "support" not in prompt_text(item)


def test__arc_row_to_item__given_numeric_answer_key__maps_to_correct_choice() -> None:
    # ARRANGE
    row = {"id": "Mercury_1", "question": "Pick three.",
           "choices": {"text": ["one", "two", "three", "four"], "label": ["1", "2", "3", "4"]},
           "answerKey": "3"}

    # ACT
    item, why = arc_row_to_item(row, "arc_challenge")

    # ASSERT
    assert why is None
    assert item.choices[item.label] == "three"


def test__arc_row_to_item__given_five_choices__keeps_all_five() -> None:
    # ARRANGE
    row = {"id": "q5", "question": "Five?",
           "choices": {"text": ["a", "b", "c", "d", "e"], "label": ["A", "B", "C", "D", "E"]},
           "answerKey": "E"}

    # ACT
    item, _ = arc_row_to_item(row, "arc_easy")

    # ASSERT
    assert len(item.choices) == 5
    assert item.choices[item.label] == "e"


@pytest.mark.parametrize("row, reason", [
    ({"id": "k", "question": "Q?", "choices": {"text": ["a", "b"], "label": ["A", "B"]}, "answerKey": "C"},
     "answer key"),
    ({"id": "d", "question": "Q?", "choices": {"text": ["same", "Same ", "x"], "label": ["A", "B", "C"]},
      "answerKey": "A"}, "correct answer repeated"),
    ({"id": "e", "question": "Q?", "choices": {"text": ["a", " "], "label": ["A", "B"]}, "answerKey": "A"},
     "empty choice text"),
])
def test__arc_row_to_item__given_unusable_row__filters_with_reason(row, reason) -> None:
    # ARRANGE / ACT
    item, why = arc_row_to_item(row, "arc_easy")

    # ASSERT
    assert item is None
    assert reason in why


def test__arc_row_to_item__given_repeated_wrong_choice__keeps_item_without_the_repeat() -> None:
    # ARRANGE: "dog" appears twice but is wrong; the correct answer "cat" is unique.
    row = {"id": "r", "question": "Which says meow?",
           "choices": {"text": ["dog", "cat", "Dog ", "cow"], "label": ["A", "B", "C", "D"]}, "answerKey": "B"}

    # ACT
    item, note = arc_row_to_item(row, "arc_easy")

    # ASSERT
    assert sorted(item.choices) == ["cat", "cow", "dog"]
    assert item.choices[item.label] == "cat"
    assert note == "removed 1 repeated wrong choice(s)"


def test__obqa_row_to_item__given_row__uses_question_stem() -> None:
    # ARRANGE
    row = {"id": "7-980", "question_stem": "The sun is", "choices": {"text": ["hot", "cold"], "label": ["A", "B"]},
           "answerKey": "A"}

    # ACT
    item, _ = obqa_row_to_item(row)

    # ASSERT
    assert item.question == "The sun is"
    assert item.choices[item.label] == "hot"


def test__rows_to_items__given_bad_and_repaired_rows__logs_both_and_keeps_usable_ones() -> None:
    # ARRANGE: row 1 repeats the correct answer (ambiguous); row 2 repeats a wrong choice.
    rows = [sciq_row(0), {**sciq_row(1), "distractor1": "right 1"},
            {**sciq_row(2), "distractor3": "wrong a 2"}]

    # ACT
    items, filtered, modified = rows_to_items("sciq", "test", rows)

    # ASSERT
    assert [it.uid for it in items] == ["sciq/test-0", "sciq/test-2"]
    assert [len(it.choices) for it in items] == [4, 3]
    assert filtered == [{"id": "sciq/test-1", "reason": "correct answer repeated as another choice"}]
    assert modified == [{"id": "sciq/test-2", "note": "removed 1 repeated wrong choice(s)"}]


def test__content_key__given_reordered_and_recased_choices__is_unchanged() -> None:
    # ARRANGE / ACT
    k1 = content_key("What  is X?", ["Alpha", "beta"])
    k2 = content_key("what is x?", ["BETA", "alpha "])

    # ASSERT
    assert k1 == k2


# ---------------------------------------------------------------- splits


def small_splits(**kw):
    train = synthetic_items("train", 60)
    val = synthetic_items("validation", 12, start=100)
    test = {"sciq": synthetic_items("test", 10, start=200)}
    args = dict(train_sizes=(5, 20), seeds=(0, 1, 2), n_tune=6, n_cal=6)
    args.update(kw)
    return build_splits(train, val, test, **args), train, val, test


def test__build_splits__given_pools__partitions_share_no_item_or_content() -> None:
    # ARRANGE / ACT
    s, *_ = small_splits()

    # ASSERT
    parts = {"tune": s["tune"], "cal": s["calibration"], "test": s["test"]["sciq"]}
    for seed in (0, 1, 2):
        parts[f"train{seed}"] = s["train"][seed][20]
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if a.startswith("train") and b.startswith("train"):
                continue   # different seeds may reuse training items
            assert not {x.uid for x in parts[a]} & {x.uid for x in parts[b]}, (a, b)
            assert not all_keys(parts[a]) & all_keys(parts[b]), (a, b)


def test__build_splits__given_sizes__subsets_of_one_seed_are_nested_prefixes() -> None:
    # ARRANGE / ACT
    s, *_ = small_splits()

    # ASSERT
    for seed in (0, 1, 2):
        assert s["train"][seed][5] == s["train"][seed][20][:5]
    assert s["train"][0][20] != s["train"][1][20]


def test__build_splits__given_same_inputs__is_deterministic() -> None:
    # ARRANGE / ACT
    s1, *_ = small_splits()
    s2, *_ = small_splits()

    # ASSERT
    assert manifest(s1) == manifest(s2)


def test__build_splits__given_training_item_duplicating_test__drops_it_from_training() -> None:
    # ARRANGE: a training item with the same content as test item 200, choices re-ordered.
    train = synthetic_items("train", 30)
    clone = make_item("sciq", "train-clone", "question NUMBER 200?",
                      ["wrong c 200", "right 200", "wrong a 200", "wrong b 200"], 1)
    test = {"sciq": synthetic_items("test", 5, start=200)}

    # ACT
    s = build_splits(train + [clone], synthetic_items("validation", 4, start=100), test,
                     train_sizes=(10,), seeds=(0,), n_tune=2, n_cal=2)

    # ASSERT: the test set is untouched and the clone is logged as dropped.
    assert s["test"]["sciq"] == test["sciq"]
    assert s["train_pool_size"] == 30
    assert {"uid": "sciq/train-clone", "duplicate_of": "sciq/test-200",
            "reason": "training item duplicates a test item"} in s["log"]["dropped"]


@pytest.mark.parametrize("drop, expected_pool", [(True, 30), (False, 31)])
def test__build_splits__given_training_item_with_test_question_text__drops_it_only_when_asked(
        drop, expected_pool) -> None:
    # ARRANGE: same question as test item 200 but different choices, so not an exact duplicate.
    train = synthetic_items("train", 30)
    near = make_item("sciq", "train-near", "Question number 200?", ["right 200", "x", "y", "z"], 0)
    test = {"sciq": synthetic_items("test", 5, start=200)}

    # ACT
    s = build_splits(train + [near], synthetic_items("validation", 4, start=100), test,
                     train_sizes=(10,), seeds=(0,), n_tune=2, n_cal=2, drop_same_question=drop)

    # ASSERT
    assert s["train_pool_size"] == expected_pool
    reasons = [x["reason"] for x in s["log"]["dropped"] if x["uid"] == "sciq/train-near"]
    assert reasons == (["training item has the same question as a test item"] if drop else [])


def test__build_splits__given_small_validation_pool__takes_shortfall_from_training() -> None:
    # ARRANGE / ACT
    s, train, *_ = small_splits(n_tune=8, n_cal=8)

    # ASSERT: 12 validation items, 4 more taken from the 60 training items.
    assert len(s["tune"]) + len(s["calibration"]) == 16
    assert s["train_pool_size"] == 56
    assert s["log"]["notes"]


def test__build_splits__given_size_above_pool__raises() -> None:
    # ARRANGE / ACT / ASSERT
    with pytest.raises(ValueError, match="exceeds"):
        small_splits(train_sizes=(100,))


def test__items_from_manifest__given_unchanged_items__rebuilds_partition() -> None:
    # ARRANGE
    s, train, val, test = small_splits()
    pool = {it.uid: it for it in train + val + test["sciq"]}
    m = manifest(s)

    # ACT
    rebuilt = items_from_manifest(m["tune"], pool)

    # ASSERT
    assert rebuilt == s["tune"]


def test__items_from_manifest__given_changed_item__raises_hash_mismatch() -> None:
    # ARRANGE
    s, train, val, test = small_splits()
    pool = {it.uid: it for it in train + val + test["sciq"]}
    entry = manifest(s)["tune"][0]
    original = pool[entry["uid"]]
    pool[entry["uid"]] = original.__class__(original.uid, original.source, original.question + " edited",
                                            original.choices, original.label, original.perm)

    # ACT / ASSERT
    assert item_hash(pool[entry["uid"]]) != entry["hash"]
    with pytest.raises(ValueError, match="hash mismatch"):
        items_from_manifest([entry], pool)
