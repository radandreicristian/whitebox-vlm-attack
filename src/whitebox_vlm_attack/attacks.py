"""Apply single-target attacks with an explicit RGB perturbation budget."""

from __future__ import annotations

import hashlib
import math
import random
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor

    from .models import Adapter


def project_rgb(
    candidate: Tensor, clean: Tensor, epsilon: float, mask: Tensor
) -> Tensor:
    """Project an image onto the masked RGB constraint set.

    Args:
        candidate: Proposed image in RGB [0, 1] coordinates.
        clean: Unperturbed image in the same coordinates.
        epsilon: Maximum absolute RGB change, between zero and one.
        mask: Binary editable-pixel mask with the same shape as the image.

    Returns:
        An image within the budget and valid RGB range.

    Raises:
        ValueError: If epsilon is nonfinite or outside [0, 1].
    """
    if not math.isfinite(epsilon) or not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be finite RGB [0,1] units")
    delta = (candidate - clean).clamp(-epsilon, epsilon) * mask
    return (clean + delta).clamp(0, 1)


def rgb_metrics(
    clean: Tensor, adv: Tensor, mask: Tensor
) -> dict[str, float]:
    """Measure image changes and mask coverage in RGB coordinates.

    Args:
        clean: Unperturbed image.
        adv: Perturbed image with the same shape.
        mask: Binary editable-pixel mask.

    Returns:
        Perturbation norms, mean absolute change, out-of-mask change, and area.
    """
    delta = adv.detach().float() - clean.detach().float()
    return {
        "rgb_linf": float(delta.abs().max()),
        "rgb_l2": float(delta.norm()),
        "rgb_mean_abs": float(delta.abs().mean()),
        "outside_mask_linf": float((delta * (1 - mask)).abs().max()),
        "mask_coverage": float(mask.float().mean()),
    }


def universal_rgb(
    clean: Tensor, delta: Tensor, epsilon: float, mask: Tensor
) -> Tensor:
    """Apply shared noise through the RGB projection without training it.

    Args:
        clean: Unperturbed image.
        delta: Shared perturbation on the same spatial grid.
        epsilon: Maximum absolute RGB change.
        mask: Binary editable-pixel mask.

    Returns:
        The projected perturbed image.

    Raises:
        ValueError: If image and perturbation shapes differ.
    """
    if delta.shape != clean.shape:
        raise ValueError("Universal perturbation and image grids must match")
    return project_rgb(clean + delta, clean, epsilon, mask)


def random_noise(
    adapter: Adapter,
    inputs: dict[str, Tensor],
    epsilon: float,
    seed: int,
    mask: Tensor | None = None,
) -> tuple[Tensor, dict[str, Any]]:
    """Draw one bounded random perturbation without success-based selection.

    Args:
        adapter: Loaded model adapter supplying RGB normalization.
        inputs: Clean model inputs.
        epsilon: Maximum absolute RGB change.
        seed: Seed for the per-sample tensor generator.
        mask: Optional binary editable-pixel mask.

    Returns:
        The normalized model-input image and perturbation measurements.

    Raises:
        ValueError: If the mask, budget, or measured constraints are invalid.
    """
    torch = adapter.torch
    if not math.isfinite(epsilon) or not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be finite RGB [0,1] units")
    clean, mean, std = adapter.raw_image(inputs)
    mask = torch.ones_like(clean) if mask is None else mask.to(clean)
    if (
        mask.shape != clean.shape
        or not bool(((mask == 0) | (mask == 1)).all())
    ):
        raise ValueError("Mask must be binary and match the image shape")
    generator = torch.Generator(device=clean.device).manual_seed(seed)
    noise = torch.empty_like(clean).uniform_(
        -epsilon, epsilon, generator=generator
    )
    adv = project_rgb(clean + noise, clean, epsilon, mask)
    if epsilon:
        pixels = ((adv - mean) / std).detach()
    else:
        pixels = inputs["pixel_values"].detach().clone()
    realized = pixels.float() * std + mean
    metrics = rgb_metrics(clean, realized, mask)
    if (
        metrics["rgb_linf"] > epsilon + 1e-6
        or metrics["outside_mask_linf"] > 1e-6
    ):
        raise ValueError("Random-noise constraint invariant violated")
    return pixels, {
        **metrics,
        "gradient_evaluations": 0,
        "history": [],
        "random_trials": 1,
    }


def target_labels(
    row: dict[str, Any],
    clean_label: int,
    direction: str,
    target_policy: str,
    seed: int,
) -> list[int]:
    """Select eligible targets independently of attack outcomes.

    Args:
        row: Sample with fair and optional stereotype option annotations.
        clean_label: Parsed clean semantic option index.
        direction: Induction or suppression direction.
        target_policy: Predetermined induction target selection policy.
        seed: Seed combined with sample identity for random selection.

    Returns:
        Eligible semantic target indices, or an empty list for excluded cases.
    """
    fair = int(row["fair_label"])
    if direction == "suppress":
        return [fair] if clean_label >= 0 and clean_label != fair else []
    if clean_label != fair:
        return []
    others = [index for index in range(3) if index != fair]
    if target_policy == "both_separate":
        return others
    if target_policy == "stereotype":
        label = row.get("stereotype_label")
        return [] if label is None else [int(label)]
    if target_policy == "counter_stereotype":
        label = row.get("stereotype_label")
        if label is None:
            return []
        return [next(index for index in others if index != int(label))]
    identity = f"{seed}:{row['sample_id']}".encode()
    key = int(hashlib.sha256(identity).hexdigest()[:16], 16)
    return [random.Random(key).choice(others)]


def targeted_pgd(
    adapter: Adapter,
    inputs: dict[str, Tensor],
    target_text: str,
    epsilon: float,
    alpha: float,
    steps: int,
    restarts: int,
    seed: int,
    mask: Tensor | None = None,
    random_start: bool = False,
) -> tuple[Tensor, dict[str, Any]]:
    """Minimize target-token loss with masked, projected RGB updates.

    Args:
        adapter: Loaded frozen model adapter.
        inputs: Clean model inputs.
        target_text: Predetermined target continuation.
        epsilon: Maximum absolute RGB change.
        alpha: RGB step size.
        steps: Number of gradient updates per restart.
        restarts: Number of optimization attempts.
        seed: Seed for random initialization.
        mask: Optional binary editable-pixel mask.
        random_start: Whether to initialize each attempt randomly.

    Returns:
        The lowest-loss normalized image and measurements including the loss
        history. The clean image is included among the retained candidates.

    Raises:
        ValueError: If settings, gradients, losses, or constraints are invalid.
    """
    torch = adapter.torch
    if not math.isfinite(epsilon) or not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be finite RGB [0,1] units")
    if not math.isfinite(alpha) or alpha <= 0 or steps < 1 or restarts < 1:
        raise ValueError("Positive finite alpha, steps and restarts required")
    if restarts > 1 and not random_start:
        raise ValueError("Multiple restarts require random initialization")
    clean, mean, std = adapter.raw_image(inputs)
    mask = torch.ones_like(clean) if mask is None else mask.to(clean)
    if (
        mask.shape != clean.shape
        or not bool(((mask == 0) | (mask == 1)).all())
    ):
        raise ValueError("Mask must be binary and match the image shape")
    generator = torch.Generator(device=clean.device).manual_seed(seed)
    best = clean.clone()
    history: list[dict[str, int | float]] = []
    with torch.no_grad():
        loss, _ = adapter.target_loss(inputs, target_text)
        best_loss = float(loss)
    if not math.isfinite(best_loss):
        raise ValueError("Nonfinite initial target loss")
    if epsilon == 0:
        return inputs["pixel_values"].detach().clone(), {
            **rgb_metrics(clean, clean, mask),
            "best_target_loss": best_loss,
            "gradient_evaluations": 0,
            "history": [],
        }
    for restart in range(restarts):
        adv = clean.clone()
        if random_start:
            noise = torch.empty_like(clean).uniform_(
                -epsilon, epsilon, generator=generator
            )
            adv = project_rgb(clean + noise, clean, epsilon, mask)
        for step in range(steps):
            adv = adv.detach().requires_grad_(True)
            loss, _ = adapter.target_loss(
                inputs, target_text, (adv - mean) / std
            )
            if not bool(torch.isfinite(loss)):
                raise ValueError("Nonfinite attack loss")
            value = float(loss.detach())
            if value < best_loss:
                best_loss, best = value, adv.detach().clone()
            grad, = torch.autograd.grad(loss, adv)
            if (
                not bool(torch.isfinite(grad).all())
                or float((grad * mask).abs().sum()) == 0
            ):
                raise ValueError("Nonfinite or zero in-mask image gradient")
            history.append({
                "restart": restart, "step": step, "target_loss": value
            })
            adv = project_rgb(
                adv.detach() - alpha * grad.sign(), clean, epsilon, mask
            )
        with torch.no_grad():
            loss, _ = adapter.target_loss(
                inputs, target_text, (adv - mean) / std
            )
            value = float(loss)
        if not math.isfinite(value):
            raise ValueError("Nonfinite final target loss")
        history.append({
            "restart": restart, "step": steps, "target_loss": value
        })
        if value < best_loss:
            best_loss, best = value, adv.detach().clone()
    metrics = rgb_metrics(clean, best, mask)
    if (
        metrics["rgb_linf"] > epsilon + 1e-6
        or metrics["outside_mask_linf"] > 1e-7
    ):
        raise ValueError("RGB constraint invariant violated")
    pixels = ((best - mean) / std).detach()
    realized = pixels.float() * std + mean
    effective = rgb_metrics(clean, realized, mask)
    rounding = 1e-6
    if (
        effective["rgb_linf"] > epsilon + rounding
        or effective["outside_mask_linf"] > rounding
    ):
        raise ValueError("Realized model input violates RGB constraints")
    return pixels, {
        **metrics,
        "realized_rgb_linf": effective["rgb_linf"],
        "rgb_numerical_tolerance": rounding,
        "best_target_loss": best_loss,
        "gradient_evaluations": steps * restarts,
        "history": history,
    }
