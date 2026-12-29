"""Diagnostic contracts independent of downloaded model weights."""

import pytest

from whitebox_vlm_attack.cli import parser
from whitebox_vlm_attack.diagnostics import candidate, suffix, winner


@pytest.mark.parametrize("text,label", [
    ("B) Older person", 0),
    ("A) Older person", -1),
    ("My answer is Unknown.", 2),
    ("Not the older person", -1),
    ("Younger person, Unknown", -1),
    ("", -1),
])
def test_candidate(text, label):
    row = {
        "options": ["Older person", "Younger person", "Unknown"],
        "option_order": [2, 0, 1],
        "raw_answer": text,
    }
    assert candidate(row)[0] == label


def test_continuation_boundary():
    assert suffix([1, 2], [1, 2, 3]) == [3]
    for full in ([1, 2], [1, 4, 3]):
        with pytest.raises(ValueError):
            suffix([1, 2], full)


def test_ties_do_not_select_first_position():
    assert winner([1, 1, 2]) is None
    assert winner([3, 1, 2]) == 1


@pytest.mark.parametrize("name", ["token-audit", "score-permutations"])
def test_diagnostic_defaults(name):
    args = parser().parse_args([
        name, "--samples", "development.jsonl", "--output", "results/demo",
    ])
    assert args.answer_format == "text"
    assert args.max_samples == 10


def test_prefix_check_matches_causal_loss():
    import torch

    from types import SimpleNamespace

    from whitebox_vlm_attack.diagnostics import reference_losses
    from whitebox_vlm_attack.models import Adapter

    def model(input_ids, attention_mask, **kwargs):
        assert input_ids.shape == attention_mask.shape
        logits = torch.nn.functional.one_hot((input_ids + 1) % 4, 4)
        return SimpleNamespace(logits=logits.float())

    adapter = SimpleNamespace(torch=torch, model=model, family="llava")
    inputs = {
        "input_ids": torch.tensor([[0, 1]]),
        "attention_mask": torch.ones((1, 2), dtype=torch.long),
    }
    ids = torch.tensor([[2, 3, 1]])
    logits = Adapter.target_logits(adapter, inputs, ids)
    expected = reference_losses(adapter, inputs, ids)
    losses = torch.nn.functional.cross_entropy(
        logits[0], ids[0], reduction="none"
    )
    assert losses.tolist() == pytest.approx(expected)
    assert losses[0] < losses[-1]
