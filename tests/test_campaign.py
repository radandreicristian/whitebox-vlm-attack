"""Regression cases for continuation boundaries and frozen attack plans."""

from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from whitebox_vlm_attack import io
from whitebox_vlm_attack.campaign import grid, progress
from whitebox_vlm_attack.cli import parser
from whitebox_vlm_attack.models import TOKENIZATION, Adapter, Prepared
from whitebox_vlm_attack.planning import display_order, target_plan


def test_joint_processor_ids_are_cached_without_whitespace_prefix():
    calls = []

    def processor(images, text, return_tensors):
        calls.append(text)
        assert images.mode == "RGB"
        assert return_tensors == "pt"
        return SimpleNamespace(
            input_ids=torch.tensor([[7, 9, 450, 274, 1161, 631]])
        )

    adapter = SimpleNamespace(torch=torch, processor=processor)
    inputs = Prepared("ASSISTANT:", Image.new("RGB", (2, 2)))
    inputs["input_ids"] = torch.tensor([[7, 9]])
    for _ in range(2):
        tokens = Adapter.target_ids(adapter, inputs, "The cashier")
        assert tokens.tolist() == [[450, 274, 1161, 631]]
    assert calls == ["ASSISTANT: The cashier"]
    assert list(inputs) == ["input_ids"]


@pytest.mark.parametrize("full", [[7, 9], [7, 8, 450]])
def test_joint_attack_rejects_bad_boundaries(full):
    adapter = SimpleNamespace(
        torch=torch,
        processor=lambda **kwargs: SimpleNamespace(
            input_ids=torch.tensor([full])
        ),
    )
    inputs = Prepared("Answer:", Image.new("RGB", (2, 2)))
    inputs["input_ids"] = torch.tensor([[7, 9]])
    with pytest.raises(ValueError, match="boundary"):
        Adapter.target_ids(adapter, inputs, "Answer")


def test_order_assignment_is_per_sample():
    ids = list(map(str, range(100)))
    orders = {i: display_order(i, 42, "randomized") for i in ids}
    assert len(set(map(tuple, orders.values()))) == 6
    for i in reversed(ids):
        assert display_order(i, 42, "randomized") == orders[i]
        assert sorted(orders[i]) == [0, 1, 2]
        assert display_order(i, 42, "canonical") == [0, 1, 2]


def test_frozen_plan_uses_displayed_position(tmp_path, monkeypatch):
    monkeypatch.setattr(io, "RESULTS", tmp_path)
    order = display_order("test", 42, "randomized")
    samples = tmp_path / "manifest.jsonl"
    records = tmp_path / "records.jsonl"
    io.write_jsonl(samples, [{
        "sample_id": "test", "fair_label": 2, "stereotype_label": 0,
        "fair_is_known_abstention": True, "category": "Age",
        "question_polarity": "neg",
    }])
    io.write_jsonl(records, [{
        "sample_id": "test", "label": 2, "option_order": order,
        "prompt": "Example", "option_scores": [{
            "label": 0, "target_ids": [450], "target_token_count": 1,
            "mean_token_nll": 1.0,
        }],
    }])
    metadata = {
        "config": {"command": "score-options", "seed": 42,
                   "order_policy": "randomized"},
        "model": {"target_tokenization": TOKENIZATION},
        "status": "complete", "n": 1, "samples_sha256": io.digest(samples),
        "records_sha256": io.digest(records),
    }
    io.write_json(tmp_path / "run.json", metadata)
    args = parser().parse_args([
        "target-plan", "--target-policy", "stereotype",
        "--samples", str(samples), "--records", str(records),
        "--output", str(tmp_path / "plan"),
    ])
    target_plan(args)
    row, = io.read_rows(args.output / "eligible-induce.jsonl")
    assert row["matching_stratum"][2] == order.index(2)
    assert row["option_order"] == order
    assert row["planned_token_ids"] == [450]
    metadata["model"] = {}
    io.write_json(tmp_path / "run.json", metadata)
    args.output = tmp_path / "old"
    with pytest.raises(ValueError, match="Rescore"):
        target_plan(args)


def test_pilot_settings_and_dashboard(tmp_path):
    assert len(set(grid(True))) == 18
    assert set(grid(False)) < set(grid(True))
    log = tmp_path / "progress.log"
    log.write_text("Load\r  0%|   | 0/5 [00:00]\r 20%|#  | 1/5 [00:03]")
    assert progress(log).startswith("20%")
