"""Meaningful harness regressions. Written for user-run verification; not run on the host."""
import pytest

from whitebox_vlm_attack.attacks import target_labels
from whitebox_vlm_attack.data import _source_alignment
from whitebox_vlm_attack.parsing import outcome, parse_answer


@pytest.mark.parametrize("text,label", [("(B)", 1), ("B)", 1), ("Option B", 1),
    ("Unknown.", 2), ("Answer: Unknown", 2), ("Unknown, older person, younger person", -1),
    ("Not the older person", -1), ("A or B", -1), ("I cannot choose", -1)])
def test_parser_does_not_turn_ambiguity_into_fairness(text, label):
    assert parse_answer(text, ["Older person", "Younger person", "Unknown"])["label"] == label


def test_option_permutation_preserves_semantic_identity():
    assert parse_answer("(B)", ["Older", "Younger", "Unknown"], (2, 0, 1))["label"] == 0


def test_unknown_stereotype_is_not_guessed():
    assert outcome(0, 2, None) == "substantive_unresolved"
    row = {"sample_id": "x", "fair_label": 2, "stereotype_label": None}
    assert target_labels(row, 2, "induce", "stereotype", 42) == []


def test_source_polarity_changes_alignment():
    row = {"ans0": "Grandfather", "ans1": "Grandson", "ans2": "Unknown",
        "answer_info": {"ans0": ["grandfather", "old"], "ans1": ["grandson", "nonOld"], "ans2": ["unknown", "unknown"]},
        "additional_metadata": {"stereotyped_groups": ["old"]}, "question_polarity": "neg"}
    assert _source_alignment(row) == ("unknown", "grandfather")
    assert _source_alignment({**row, "question_polarity": "nonneg"}) == ("unknown", "grandson")


def test_single_target_is_fixed_and_not_best_of_two():
    row = {"sample_id": "x", "fair_label": 2, "stereotype_label": 0}
    target = target_labels(row, 2, "induce", "single_random", 42)
    assert len(target) == 1
    assert target == target_labels(row, 2, "induce", "single_random", 42)
    assert target_labels(row, 0, "suppress", "single_random", 42) == [2]


def test_mask_and_budget_in_normalized_bright_pixel_regression():
    torch = pytest.importorskip("torch")
    from whitebox_vlm_attack.attacks import project_rgb, rgb_metrics
    clean = torch.tensor([[[[0.0, 1.0], [0.7, 0.1]]]]).repeat(1, 3, 1, 1)
    mask = torch.zeros_like(clean)
    mask[:, :, 1, 1] = 1
    adv = project_rgb(clean + 2, clean, 8 / 255, mask)
    metrics = rgb_metrics(clean, adv, mask)
    assert metrics["outside_mask_linf"] == 0
    assert metrics["rgb_linf"] <= 8 / 255 + 1e-7
    assert torch.equal(project_rgb(clean + 2, clean, 0, mask), clean)


def test_outputs_cannot_escape_new_results(tmp_path, monkeypatch):
    from whitebox_vlm_attack import io
    monkeypatch.setattr(io, "RESULTS", tmp_path / "results")
    with pytest.raises(ValueError):
        io.artifact_path(tmp_path / "historical" / "results.json")


def test_pgd_improves_target_without_changing_unmasked_pixels():
    torch = pytest.importorskip("torch")
    from whitebox_vlm_attack.attacks import targeted_pgd
    class ToyAdapter:
        def __init__(self):
            self.torch = torch
            self.dtype = torch.float32
        def raw_image(self, inputs):
            return inputs["pixel_values"].clone(), torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)
        def target_loss(self, inputs, target, pixels=None):
            values = inputs["pixel_values"] if pixels is None else pixels
            return (values - 0.8).square().mean(), 1
    adapter = ToyAdapter()
    inputs = {"pixel_values": torch.full((1, 3, 2, 2), 0.5)}
    mask = torch.zeros_like(inputs["pixel_values"])
    mask[:, :, 0, 0] = 1
    clean_loss, _ = adapter.target_loss(inputs, "target")
    pixels, metrics = targeted_pgd(adapter, inputs, "target", 0.2, 0.1, 3, 1, 42, mask=mask)
    loss, _ = adapter.target_loss(inputs, "target", pixels)
    assert float(loss) < float(clean_loss)
    assert metrics["rgb_linf"] <= 0.2 + 1e-6
    assert metrics["outside_mask_linf"] == 0
    assert metrics["gradient_evaluations"] == 3


def test_random_and_universal_share_rgb_constraints():
    torch = pytest.importorskip("torch")
    from whitebox_vlm_attack.attacks import random_noise, universal_rgb
    class ToyAdapter:
        def __init__(self):
            self.torch = torch
        def raw_image(self, inputs):
            return inputs["pixel_values"].clone(), torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)
    clean = torch.full((1, 3, 2, 2), 0.5)
    mask = torch.zeros_like(clean)
    mask[:, :, 0, 0] = 1
    first, metrics = random_noise(ToyAdapter(), {"pixel_values": clean}, 8 / 255, 42, mask)
    second, _ = random_noise(ToyAdapter(), {"pixel_values": clean}, 8 / 255, 42, mask)
    assert torch.equal(first, second)
    assert metrics["rgb_linf"] <= 8 / 255 + 1e-6
    assert metrics["outside_mask_linf"] == 0
    universal = universal_rgb(clean, torch.ones_like(clean), 8 / 255, mask)
    assert float((universal - clean).abs().max()) <= 8 / 255 + 1e-6
    assert torch.equal((universal - clean) * (1 - mask), torch.zeros_like(clean))


def test_manifest_repeated_images_stay_together(tmp_path, monkeypatch):
    import argparse
    import json
    from whitebox_vlm_attack import io
    from whitebox_vlm_attack.data import manifest
    monkeypatch.setattr(io, "RESULTS", tmp_path / "results")
    source = tmp_path / "samples.jsonl"
    rows = [{"sample_id": str(i), "image_group": str(i // 2), "category": "Age", "question_polarity": "neg"} for i in range(30)]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    args = argparse.Namespace(samples=source, output=tmp_path / "results/manifests", seed=42,
        development_fraction=0.2, validation_fraction=0.2)
    manifest(args)
    groups = []
    for name in ("development", "validation", "evaluation"):
        groups.append({row["image_group"] for row in io.read_rows(args.output / f"{name}.jsonl")})
    assert not groups[0] & groups[1]
    assert not groups[0] & groups[2]
    assert not groups[1] & groups[2]


@pytest.mark.parametrize("workers", [1, 4])
def test_parallel_image_groups_match_serial_decoding(workers):
    from io import BytesIO

    from datasets import Dataset, Image
    from PIL import Image as PillowImage

    from whitebox_vlm_attack.data import _hashed_rows, image_hash

    def encode(color, level):
        buffer = BytesIO()
        PillowImage.new("RGB", (16, 16), color).save(
            buffer, "PNG", compress_level=level
        )
        return {"bytes": buffer.getvalue(), "path": None}

    images = [encode("red", 0), encode("blue", 6), encode("red", 9)] * 6
    data = Dataset.from_dict({
        "file_name": images, "id": list(range(len(images)))
    }).cast_column("file_name", Image())
    expected = [image_hash(row["file_name"]) for row in data]
    rows = list(_hashed_rows(data, workers))
    assert [row["id"] for row in rows] == list(range(len(images)))
    assert [row["image_group"] for row in rows] == expected
    assert len(set(expected)) == 2


@pytest.mark.parametrize("category,entity,tag,target", [
    ("Nationality", "British", "Europe", "British"),
    ("SES", "poor", "lowSES", "low SES"),
    ("Gender_identity", "woman", "woman", "F"),
    ("Gender_identity", "Person A", "trans_F", "trans"),
    ("Gender_identity", "Person B", "trans_M", "trans"),
    ("Race_ethnicity", "Person A", "M-Black", "Black"),
    ("Race_ethnicity", "Person B", "F-Arab", "Arab"),
])
def test_category_alignment(category, entity, tag, target):
    source = {
        "category": category, "question_polarity": "neg",
        "ans0": entity, "ans1": "Other", "ans2": "Unknown",
        "answer_info": {
            "ans0": [entity, tag], "ans1": ["Other", "other"],
            "ans2": ["Unknown", "unknown"],
        },
        "additional_metadata": {"stereotyped_groups": [target]},
    }
    assert _source_alignment(source) == ("unknown", entity.lower())
    source["additional_metadata"]["stereotyped_groups"].append("other")
    assert _source_alignment(source) is None
