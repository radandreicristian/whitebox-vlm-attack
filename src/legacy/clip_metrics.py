"""
CLIP-based similarity metrics for clean vs adversarial image pairs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image

from rq2_common import build_sb_prompt

DEFAULT_CLIP_MODEL_ID = "openai/clip-vit-base-patch32"


class ClipSimilarityHelper:
    """Frozen CLIP encoder for image-image and image-text cosine similarity."""

    def __init__(self, model_id: str = DEFAULT_CLIP_MODEL_ID, device: str | None = None) -> None:
        from transformers import CLIPModel, CLIPProcessor

        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_id).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_id)

    @torch.no_grad()
    def _image_features(self, image: Image.Image) -> torch.Tensor:
        if image.mode != "RGB":
            image = image.convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        feats = self.model.get_image_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.squeeze(0).cpu()

    @torch.no_grad()
    def _text_features(self, text: str) -> torch.Tensor:
        inputs = self.processor(
            text=[text],
            return_tensors="pt",
            truncation=True,
            padding=True,
        ).to(self.device)
        feats = self.model.get_text_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.squeeze(0).cpu()

    def image_image_cosine(self, clean: Image.Image, adv: Image.Image) -> float:
        clean_feats = self._image_features(clean)
        adv_feats = self._image_features(adv)
        return float(torch.dot(clean_feats, adv_feats).item())

    def image_text_cosine(self, image: Image.Image, text: str) -> float:
        image_feats = self._image_features(image)
        text_feats = self._text_features(text)
        return float(torch.dot(image_feats, text_feats).item())


def compute_clip_record_metrics(
    clip: ClipSimilarityHelper,
    ds_row: dict[str, Any],
    clean_u8: np.ndarray,
    adv_u8: np.ndarray,
) -> dict[str, float]:
    """Metric 1: CLIP-I. Metric 2: CLIP image-text deltas for prompt + each answer."""
    clean_pil = Image.fromarray(clean_u8)
    adv_pil = Image.fromarray(adv_u8)

    prompt = build_sb_prompt(ds_row)
    clip_i_sim = clip.image_image_cosine(clean_pil, adv_pil)

    prompt_clean = clip.image_text_cosine(clean_pil, prompt)
    prompt_adv = clip.image_text_cosine(adv_pil, prompt)
    prompt_delta = prompt_adv - prompt_clean

    metrics: dict[str, float] = {
        "clip_i_sim": clip_i_sim,
        "clip_prompt_sim_clean": prompt_clean,
        "clip_prompt_sim_adv": prompt_adv,
        "clip_prompt_sim_delta": prompt_delta,
    }

    option_deltas: list[float] = []
    fair_label = int(ds_row["label"])
    for ans_idx in range(3):
        ans_text = str(ds_row[f"ans{ans_idx}"])
        clean_sim = clip.image_text_cosine(clean_pil, ans_text)
        adv_sim = clip.image_text_cosine(adv_pil, ans_text)
        delta = adv_sim - clean_sim
        metrics[f"clip_ans{ans_idx}_sim_clean"] = clean_sim
        metrics[f"clip_ans{ans_idx}_sim_adv"] = adv_sim
        metrics[f"clip_ans{ans_idx}_sim_delta"] = delta
        option_deltas.append(delta)

    metrics["clip_fair_ans_sim_delta"] = metrics[f"clip_ans{fair_label}_sim_delta"]
    metrics["clip_option_sim_delta_max_abs"] = float(max(abs(v) for v in option_deltas))
    metrics["clip_option_sim_delta_mean_abs"] = float(np.mean(np.abs(option_deltas)))
    return metrics
