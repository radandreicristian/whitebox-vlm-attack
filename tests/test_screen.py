"""Model-screening contracts with small in-memory tensors."""

from types import SimpleNamespace

import pytest
import torch

from whitebox_vlm_attack.cli import parser
from whitebox_vlm_attack.diagnostics import reference_losses
from whitebox_vlm_attack.models import Adapter, Prepared
from whitebox_vlm_attack.position_attack import ORDERS
from whitebox_vlm_attack.screen import screening_summary


@pytest.mark.parametrize("model", ["opt67", "vicuna7", "flanxl"])
def test_screen_defaults(model):
    args = parser().parse_args([
        "screen-model", "--model", model, "--samples", "data",
        "--output", "results/demo",
    ])
    assert args.max_samples == 8
    assert args.prompt_style == "legacy"
    assert args.answer_format == "text"
    assert args.steps == 10


def test_t5_decoder_and_prefix_alignment():
    source = torch.tensor([[2, 3]])
    instruction = torch.tensor([[1, 3]])
    pixels = torch.ones(1, requires_grad=True)
    observed = []

    def forward(input_ids, qformer_input_ids, decoder_input_ids,
                pixel_values, return_dict):
        assert torch.equal(input_ids, source)
        assert torch.equal(qformer_input_ids, instruction)
        observed.append(decoder_input_ids.tolist())
        ids = (decoder_input_ids + 1) % 4
        return SimpleNamespace(
            logits=torch.nn.functional.one_hot(ids, 4).float() * pixel_values
        )

    adapter = Adapter.__new__(Adapter)
    adapter.torch = torch
    adapter.model = forward
    adapter.seq2seq = True
    adapter.decoder_start = 0

    def tokenize(text, add_special_tokens, return_tensors):
        assert text == "Answer"
        assert not add_special_tokens
        return SimpleNamespace(input_ids=torch.tensor([[1, 2, 3]]))

    adapter.processor = SimpleNamespace(tokenizer=tokenize)
    batch = Prepared("Prompt", None)
    batch.update(input_ids=source, qformer_input_ids=instruction,
                 pixel_values=pixels)
    loss, length = adapter.target_loss(batch, "Answer")
    assert length == 3
    assert torch.autograd.grad(loss, pixels)[0].abs().item() > 0
    ref = reference_losses(adapter, batch, batch.targets["Answer"])
    assert observed == [[[0, 1, 2]], [[0]], [[0, 1]], [[0, 1, 2]]]
    assert sum(ref) / 3 == pytest.approx(loss.item())


def test_vicuna_teacher_forcing_preserves_qformer():
    def model(**batch):
        assert batch["qformer_input_ids"].tolist() == [[4, 5]]
        assert batch["input_ids"].tolist() == [[1, 2, 3]]
        assert "use_cache" not in batch
        return SimpleNamespace(logits=torch.zeros(1, 3, 10))

    adapter = SimpleNamespace(torch=torch, family="vicuna7", model=model)
    inputs = {
        "input_ids": torch.tensor([[1, 2]]),
        "qformer_input_ids": torch.tensor([[4, 5]]),
    }
    logits = Adapter.target_logits(adapter, inputs, torch.tensor([[3]]))
    assert logits.shape == (1, 1, 10)


def test_summary_distinguishes_position_and_semantics():
    responses = [
        dict(label=order[0], option_order=order, outcome="abstention",
             eligible_for_induce=True, eligible_for_suppress=False,
             stereotype_label=1)
        for order in ORDERS
    ]
    summary = screening_summary([dict(anchor=0, responses=responses)])
    assert summary["stable_valid_fraction"] == 0
    assert summary["positions_zero_based"]["0"] == 6
    assert summary["eligible_induction"] == 1
