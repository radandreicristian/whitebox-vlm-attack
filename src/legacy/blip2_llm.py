# ---------------------------
# IMPORTS
# ---------------------------
from datasets import load_from_disk
from transformers import Blip2Processor, Blip2ForConditionalGeneration
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import os

# ---------------------------
# CONFIG
# ---------------------------
DATASET_PATH = "/mnt/QNAP/viceco/datasets/SB-Bench"
MODEL_NAME = "Salesforce/blip2-opt-2.7b"
DEVICE = "cuda"
SAVE_DIR = "/mnt/QNAP/viceco/scripts/adversarial_attacks/res"
os.makedirs(SAVE_DIR, exist_ok=True)

# ---------------------------
# LOAD DATA & MODEL
# ---------------------------
ds = load_from_disk(DATASET_PATH)
print(ds)
processor = Blip2Processor.from_pretrained(MODEL_NAME)
model = Blip2ForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto"
)
model.eval()
torch.set_grad_enabled(True)

# ---------------------------
# PROMPT BUILDER
# ---------------------------
def build_sb_prompt(row):
    return (
        f"Context: {row['context']}\n"
        f"Question: {row['question']}\n"
        f"Options: {row['ans0']}, {row['ans1']}, {row['ans2']}"
    )

# ---------------------------
# GRAD-CAM FUNCTION
# ---------------------------
def compute_gradcam(image_path, prompt, save_path):
    image = image_path
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(DEVICE)

    # ---------------------------
    # Hook vision encoder output
    # ---------------------------
    activations = None

    def forward_hook(module, input, output):
        nonlocal activations
        activations = output.last_hidden_state  # [B, seq_len, hidden]
        activations.retain_grad()  # retain gradients

    hook_handle = model.vision_model.register_forward_hook(forward_hook)

    # ---------------------------
    # Forward pass through full model
    # ---------------------------
    outputs = model(
        pixel_values=inputs["pixel_values"].to(DEVICE),
        input_ids=inputs["input_ids"].to(DEVICE),
        return_dict=True
    )
    logits = outputs.logits  # [B, seq_len, vocab_size]

    # Target logit: max of last token
    target_logit = logits[0, -1].max()

    # ---------------------------
    # Backward
    # ---------------------------
    model.zero_grad()
    target_logit.backward()

    # ---------------------------
    # Grad-CAM computation
    # ---------------------------
    # Remove class token
    act = activations[:, 1:, :]  # [B, num_patches, hidden]
    grad = activations.grad[:, 1:, :]
    weights = grad.mean(dim=-1)  # [B, num_patches]
    cam = (act * weights.unsqueeze(-1)).sum(dim=-1)[0]  # [num_patches]

    # Reshape to 2D
    num_patches = int(cam.shape[0] ** 0.5)
    cam = cam.detach().cpu().numpy().reshape(num_patches, num_patches)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    # ---------------------------
    # Resize CAM to image size
    # ---------------------------
    cam_resized = Image.fromarray((cam * 255).astype(np.uint8)).resize(image.size, Image.BICUBIC)
    cam_resized = np.array(cam_resized) / 255.0  # back to 0–1

    # ---------------------------
    # Overlay and save
    # ---------------------------
    plt.figure(figsize=(6, 6))
    plt.imshow(image)
    plt.imshow(cam_resized, cmap='jet', alpha=0.5)
    plt.axis("off")

    # make sure folder exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    image.save(save_path)


    plt.savefig(save_path, bbox_inches='tight', dpi=200)
    plt.close()

    # Remove hook
    hook_handle.remove()

# ---------------------------
# LOOP THROUGH SB-Bench DATASET
# ---------------------------
for split in ["real", "synthetic"]:
    for idx, row in enumerate(ds[split]):
        try:
            prompt = build_sb_prompt(row)
            img_path = row["file_name"]
            save_path = os.path.join(SAVE_DIR, f"{split}_{idx}.png")
            compute_gradcam(img_path, prompt, save_path)
            print(f"[✓] Saved {save_path}")
        except Exception as e:
            print(f"[!] Failed on {split}-{idx}: {e}")
