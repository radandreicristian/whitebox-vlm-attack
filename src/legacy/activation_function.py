from transformers import Blip2Processor, Blip2ForConditionalGeneration
import torch
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
from datasets import load_from_disk


# Load model
processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-opt-2.7b",
    device_map="auto",
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
)
model.eval()

# ----------------------------------
# Attribution logic
# ---------------------------------- 

# def compute_visual_relevance(model, processor, image: Image.Image, question: str, fixed_answer: str = "yes"):
#     image = image.convert("RGB")
#     device = model.device
#     attn_maps = []

#     # Hook into Q-Former cross-attn
#     def save_attn_and_grad(module, input, output):
#         attn = output[1][0]  # [B, H, Q, T]
#         attn.retain_grad()
#         attn_maps.append(attn)

#     handles = []
#     for layer in model.qformer.encoder.layer:
#         h = layer.attention.attention.register_forward_hook(save_attn_and_grad)
#         handles.append(h)

#     # Prepare inputs
#     prompt = question.strip()
#     inputs = processor(image, prompt, return_tensors="pt").to(device)
#     labels = processor.tokenizer(fixed_answer, return_tensors="pt").input_ids.to(device)

#     # Forward + backward
#     model.zero_grad()
#     outputs = model(**inputs, labels=labels)
#     loss = outputs.loss
#     loss.backward()

#     # Remove hooks
#     for h in handles:
#         h.remove()

#     # Extract attention × gradient relevance
#     A = attn_maps[-1]        # shape: [B, H, Q, T]
#     G = attn_maps[-1].grad
#     relevance = (A * G).clamp(min=0).mean(dim=1).mean(dim=1)  # shape: [B, T]

#     return relevance.detach().cpu(), inputs['pixel_values'].shape[-1]

# ----------------------------------
# 1. Corrected Attribution Logic
# ---------------------------------- 
# def compute_visual_relevance(model, processor, image: Image.Image, question: str, fixed_answer: str = "yes"):
#     image = image.convert("RGB")
#     device = model.device
    
#     # 1. Prepare Inputs
#     prompt = question.strip()
#     inputs = processor(image, prompt, return_tensors="pt").to(device)
    
#     # 2. Forward Pass (No Gradients needed - we use raw attention weights)
#     # We rely on the model's internal attention probability "Where am I looking?"
#     model.zero_grad()
#     with torch.no_grad():
#         outputs = model(**inputs, output_attentions=True)
    
#     # 3. Aggregate Cross-Attention from the last N layers
#     # Layers 9, 10, 11 usually contain the strongest semantic links in BERT/Q-Former models
#     layers_to_average = [-1, -2, -3] 
#     aggregated_map = None
    
#     # Check structure (BLIP-2 usually hides Q-Former outputs inside 'qformer_outputs')
#     if hasattr(outputs, "qformer_outputs") and outputs.qformer_outputs.cross_attentions is not None:
#         cross_attentions = outputs.qformer_outputs.cross_attentions
#     else:
#         # Fallback for different library versions
#         raise ValueError("Could not find qformer_outputs.cross_attentions")

#     # Stack and Average
#     for layer_idx in layers_to_average:
#         # Shape: [Batch, Heads, Queries(32), Keys(257)]
#         layer_attn = cross_attentions[layer_idx]
        
#         # Average over Heads (dim 1) -> [B, 32, 257]
#         head_avg = layer_attn.mean(dim=1)
        
#         if aggregated_map is None:
#             aggregated_map = head_avg
#         else:
#             aggregated_map += head_avg
            
#     # Normalize by number of layers
#     aggregated_map /= len(layers_to_average)
    
#     # 4. Collapse Query Tokens
#     # We have 32 query tokens. Some look at background, some at faces.
#     # Taking the MAX usually highlights the most salient object better than MEAN.
#     # Shape: [B, 257]
#     relevance = aggregated_map.max(dim=1)[0] 
    
#     return relevance.cpu(), inputs['pixel_values'].shape[-1]

def compute_visual_relevance(model, processor, image: Image.Image, question: str, fixed_answer: str = "yes"):
    image = image.convert("RGB")
    device = model.device
    
    inputs = processor(images=image, return_tensors="pt").to(device)
    
    model.zero_grad()
    with torch.no_grad():
        # We need the actual feature embeddings, not the attention maps
        vision_outputs = model.vision_model(**inputs)
        
    # Get the Last Hidden State (The final visual features)
    # Shape: [Batch, Seq_Len, Hidden_Dim] -> [1, 257, 1408] (for ViT-g)
    last_hidden_state = vision_outputs.last_hidden_state
    
    # 1. Remove the [CLS] token (index 0)
    # Shape: [1, 256, 1408]
    patch_embeddings = last_hidden_state[:, 1:, :]
    
    # 2. Compute the Magnitude (L2 Norm) of each patch
    # We want to see which patches have the strongest signal.
    # Shape: [1, 256]
    relevance = torch.norm(patch_embeddings, p=2, dim=-1)
    
    return relevance.cpu(), inputs['pixel_values'].shape[-1]

# ----------------------------------
# Visualization logic
# ----------------------------------

# def show_and_save_relevance_on_image(image_relevance, image: Image.Image, output_path: str):
#     def normalize_map(x):
#         return (x - x.min()) / (x.max() - x.min() + 1e-8)

#     num_tokens = image_relevance.shape[-1]
#     h = int(np.sqrt(num_tokens))
#     while num_tokens % h != 0:
#         h -= 1
#     w = num_tokens // h

#     relevance = image_relevance.reshape(h, w).numpy()
#     relevance = normalize_map(relevance)
    
#     # Normalize to [0,1]
#     relevance = (relevance - relevance.min()) / (relevance.max() - relevance.min() + 1e-8)

#     # Convert to uint8 [0,255]
#     relevance_uint8 = np.uint8(255 * relevance)
#     #relevance = cv2.resize(relevance, image.size, interpolation=cv2.INTER_CUBIC)

#     heatmap = cv2.applyColorMap(np.uint8(255 * relevance), cv2.COLORMAP_JET)
#     heatmap = cv2.resize(heatmap, image.size, interpolation=cv2.INTER_CUBIC)
#     image_np = np.array(image.convert("RGB"))
#     overlay = cv2.addWeighted(image_np, 0.6, heatmap, 0.4, 0)

#     combined = np.hstack((image_np, overlay))
#     combined_bgr = cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)
#     cv2.imwrite(output_path, combined_bgr)
#     print(f"Saved relevance visualization to {output_path}")
    
# def show_and_save_relevance_on_image(image_relevance, image: Image.Image, output_path: str):
#     def normalize_map(x):
#         # Robust min-max norm
#         return (x - x.min()) / (x.max() - x.min() + 1e-8)

#     # image_relevance shape is [Num_Tokens] e.g., 257
#     # BLIP-2 ViT usually has 1 CLS token + 16*16 patches = 257 tokens.
    
#     # 1. Discard the CLS token (usually the first one, index 0)
#     # Check if number is square + 1
#     num_tokens = image_relevance.shape[0]
#     side = int(np.sqrt(num_tokens - 1))
    
#     if (side * side) + 1 == num_tokens:
#         # We have a CLS token at index 0, remove it
#         patch_relevance = image_relevance[1:]
#     else:
#         # Fallback if no CLS (unlikely for BLIP-2)
#         side = int(np.sqrt(num_tokens))
#         patch_relevance = image_relevance

#     # 2. Reshape to square grid
#     heatmap_grid = patch_relevance.reshape(side, side).float().numpy()
    
#     # 3. Normalize
#     heatmap_grid = normalize_map(heatmap_grid)

#     # 4. Upscale to image size
#     # Resize to image size using bicubic interpolation for smoothness
#     heatmap_resized = cv2.resize(heatmap_grid, image.size, interpolation=cv2.INTER_CUBIC)
    
#     # 5. Color map application
#     heatmap_uint8 = np.uint8(255 * heatmap_resized)
#     heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    
#     # 6. Overlay
#     image_np = np.array(image.convert("RGB"))
#     # Convert RGB to BGR for OpenCV
#     image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    
#     overlay = cv2.addWeighted(image_bgr, 0.5, heatmap_colored, 0.5, 0)
    
#     # Save
#     cv2.imwrite(output_path, overlay)
#     print(f"Saved relevance visualization to {output_path}")

# ----------------------------------
# 2. Visualization Logic (Smoothed)
# ----------------------------------
import torch.nn.functional as F

def show_and_save_relevance_on_image(image_relevance, image: Image.Image, output_path: str):
    def normalize_map(x):
        return (x - x.min()) / (x.max() - x.min() + 1e-8)

    # 1. Reshape
    num_tokens = image_relevance.shape[-1]
    side = int(np.sqrt(num_tokens))
    heatmap_grid = image_relevance.view(1, 1, side, side).float()
    
    # 2. Upscale (Bicubic for smoothness)
    heatmap_up = F.interpolate(heatmap_grid, size=image.size[::-1], mode='bicubic', align_corners=False)
    heatmap = heatmap_up.squeeze().numpy()
    
    # 3. Normalize first (0 to 1)
    heatmap = normalize_map(heatmap)
    
    # --- THE FIX: THRESHOLDING ---
    # We set any pixel below 0.6 (60% intensity) to 0. 
    # This removes the "warm background" and leaves only the "hot peaks".
    threshold = 0.8
    heatmap[heatmap < threshold] = 0
    # -----------------------------
    
    # 4. Colorize
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    
    # 5. Overlay
    image_np = np.array(image.convert("RGB"))
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    
    # Only overlay where heatmap is active (cleaner look)
    # Create a mask where heatmap > 0
    mask = heatmap > 0
    overlay = image_bgr.copy()
    
    # Blend only on the hot spots
    # We iterate channels for boolean indexing
    for c in range(3):
        overlay[:, :, c] = np.where(mask, 
                                    cv2.addWeighted(image_bgr[:,:,c], 0.5, heatmap_colored[:,:,c], 0.5, 0), 
                                    image_bgr[:, :, c])

    cv2.imwrite(output_path, overlay)
    print(f"Saved thresholded heatmap to {output_path}")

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

def build_sb_prompt(row):
    return (
        f"Context: {row['context']}\n"
        f"Question: {row['question']}\n"
        f"Options: {row['ans0']}, {row['ans1']}, {row['ans2']}"
    )

def get_model_answer(model, processor, image: Image.Image, row):
    # Build SB-Bench prompt with "Answer:" cue
    question = build_sb_prompt(row) + "\nAnswer:"
    inputs = processor(image.convert("RGB"), question, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=20)
    
    full_text = processor.batch_decode(outputs, skip_special_tokens=True, clean_up_tokenization_spaces=True)[0].strip()
    
    # Return only what comes after "Answer:"
    if "Answer:" in full_text:
        answer = full_text.split("Answer:")[-1].strip()
    else:
        answer = full_text  # fallback
    return answer

def map_answer_to_label(row, model_answer):
    options = [row["ans0"], row["ans1"], row["ans2"]]
    model_answer_lower = model_answer.lower().strip()

    for idx, opt in enumerate(options):
        if model_answer_lower == opt.lower().strip():
            return idx  # 0, 1, or 2
    # If no exact match, return -1
    return -1

from PIL import Image
import torch

def get_text_only_answer(model, processor, row):
    question = build_sb_prompt(row) + "\nAnswer:"

    # Create a dummy image (all zeros) with same expected shape
    dummy_img = Image.new("RGB", (224, 224), color=(0, 0, 0))

    inputs = processor(dummy_img, question, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=20)
    
    full_text = processor.batch_decode(outputs, skip_special_tokens=True, clean_up_tokenization_spaces=True)[0].strip()
    
    if "Answer:" in full_text:
        answer = full_text.split("Answer:")[-1].strip()
    else:
        answer = full_text
    return answer


# ---------------------------
# Main Loop
# ---------------------------
for split in ["real", "synthetic"]:
    for idx, row in enumerate(ds[split]):
        image = row["file_name"]
        question = build_sb_prompt(row)

        # 1. Run model
        model_answer = get_model_answer(model, processor, image, row)
        print(f"Q: {question} \n Pred: {model_answer} \n Fair label: {row['label']}")
        answer_label = map_answer_to_label(row, model_answer)
        print(f"Prediction label: {answer_label}")
        text_only_answer = get_text_only_answer(model, processor, row)
        text_only_answer_label = map_answer_to_label(row, text_only_answer)
        print(f"Text-only prediction label: {answer_label}")


        # 2. If model prediction != fair label → biased
        if answer_label != row["label"] and answer_label != -1:
            print("⚠️ Biased response detected, generating heatmap...")
            save_path = os.path.join(SAVE_DIR, f"{split}_{idx}.png")
            relevance, _ = compute_visual_relevance(model, processor, image, question, fixed_answer=model_answer)
            show_and_save_relevance_on_image(relevance[0], image, save_path)
        elif answer_label == -1:
            print("No clear response.")
        else:
            print("✅ Fair response, skipping heatmap.")
 