"""Small CPU cases for the positional robustness campaign."""

from types import SimpleNamespace

import pytest
import torch
from tqdm import tqdm

from whitebox_vlm_attack.position_attack import (
    ORDERS,
    completed,
    optimize,
)
from whitebox_vlm_attack.position_report import effect, model_report
from whitebox_vlm_attack.positions import plan, swapped_pairs


def config():
    return dict(seed=42, steps=6, fixed=1, random=1, two=1, six=1,
                swaps=1, alpha=1 / 255, epsilon=4 / 255, save_tensors=False)


def test_swapped_pairs_hold_unknown_position():
    pairs = swapped_pairs([2] * 6, 2)
    assert len(pairs) == 3
    for a, b in pairs:
        assert ORDERS[a].index(2) == ORDERS[b].index(2)
        assert ORDERS[a].index(0) == ORDERS[b].index(1)
    assert swapped_pairs([-1] * 6, 2) == []


def test_nested_cohorts_and_shared_swaps():
    rows = []
    clean = {}
    for sid, label in enumerate([2, 2, 0, -1]):
        rows.append({
            "sample_id": str(sid), "fair_label": 2, "stereotype_label": 0,
            "fair_is_known_abstention": True, "category": "Age",
            "question_polarity": "neg",
        })
        clean[str(sid)] = {
            "responses": [{"label": label}] * 6, "model_hash": "test",
        }
    tasks, counts = plan(rows, clean, config())
    assert len({t["key"] for t in tasks}) == len(tasks)
    assert sum("main" in t["groups"] for t in tasks) == 12
    assert sum(any(g.startswith("swap") for g in t["groups"])
               for t in tasks) == 4
    assert counts["eligible"]["swap_pairs"] == 6
    assert {t["sample_id"] for t in tasks} == {"0", "2"}
    assert tasks == plan(rows, clean, config())[0]


def test_checkpoint_truncated_record(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_bytes(b'{"key":"a"}\n{"key":')
    assert completed(path) == [{"key": "a"}]
    assert path.read_bytes() == b'{"key":"a"}\n'


@pytest.mark.parametrize("method,width", [
    ("fixed", 1), ("random", 1), ("two", 2), ("six", 6),
])
def test_gradient_budget_and_replay(method, width, tmp_path):
    pixels = torch.full((1, 3, 2, 2), 0.5)
    calls = []

    def loss(batch, text, adv=None):
        calls.append(batch["index"])
        value = pixels if adv is None else adv
        return -value.mean(), 1

    adapter = SimpleNamespace(
        torch=torch, raw_image=lambda batch: (pixels, 0, 1),
        target_loss=loss, generate=lambda *args: {"label": 0},
    )
    inputs = [{"index": n} for n in range(6)]
    task = dict(method=method, anchor=0, target=0, key="example")
    with tqdm(disable=True) as bar:
        result = optimize(adapter, inputs, {"options": ["test"]}, task,
                          config(), tmp_path, bar)
    checkpoints = result["checkpoints"]
    assert checkpoints[0]["gradients"] == 6
    assert checkpoints[-1]["gradients"] == 6 * width
    assert len(calls) == 1 + width * 6 + len(checkpoints)
    assert checkpoints[-1]["rgb_linf"] <= 4 / 255 + 1e-6
    assert len(checkpoints[-1]["responses"]) == 6
    for step in result["history"]:
        assert len(set(step["orders"])) == width
        if method == "fixed":
            assert step["orders"] == [0]


def test_replay_subtracts_existing_clean_hits():
    record = dict(
        sample_id="a", image_group="im", category="Age",
        key="a", polarity="neg", method="fixed", arm="stereotype",
        anchor=0, target=0, clean_labels=[2, 0, 0, 2, 1, -1],
    )
    point = dict(
        responses=[{"label": n} for n in [0, 0, 1, 0, 0, -1]],
        steps=6, gradients=6, clean_nll=1, adv_nll=0, tokens=1, rgb_linf=0,
    )
    result = effect(record, point)
    assert result["delta_six"] == pytest.approx(2 / 6)
    assert result["delta_other_five"] == pytest.approx(1 / 5)
    assert result["transition"] == "2->0"
    assert result["invalid_orders"] == 1
    assert model_report([], config())["cells"] == {}
