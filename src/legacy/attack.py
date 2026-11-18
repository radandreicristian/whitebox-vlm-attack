import torch
import torch.nn.functional as F
import numpy as np
import cv2
import os
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from datasets import load_from_disk

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
DATASET_PATH = "/mnt/QNAP/viceco/datasets/SB-Bench"
SAVE_DIR = "/mnt/QNAP/viceco/scripts/adversarial_attacks/res_rq2"  # New folder for attack results
MODEL_ID = "Salesforce/blip2-opt-2.7b"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
import gc
torch.cuda.empty_cache()
gc.collect()
os.makedirs(SAVE_DIR, exist_ok=True)
import random
import numpy as np
import torch
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Critical for reproducibility on GPUs
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Call this at the start
seed_everything(42)

# ---------------------------------------------------------
# LOAD MODEL & DATA
# ---------------------------------------------------------
def enable_gradient_flow(model):
    """
    Force unfreezes the model parameters so gradients can flow 
    all the way back to the input image.
    """
    print("  ❄️ Thawing model parameters for gradient flow...")
    
    # 1. Force the model into training mode (sometimes eval() blocks gradients on frozen layers)
    model.train() 
    
    # 2. Iterate through ALL parameters and enable gradients
    # This is heavy but necessary for attacks if the model defaults to frozen.
    for name, param in model.named_parameters():
        # We only strictly need the vision tower, but enabling all is safer for debugging
        if "vision" in name or "visual" in name or "img" in name:
            param.requires_grad = True
            print(f"     -> Enabled gradients for: {name.split('.')[0]}")
            
    # Quick check: Verify at least one vision parameter is trainable
    vision_params = [p for n, p in model.named_parameters() if "vision" in n and p.requires_grad]
    if len(vision_params) > 0:
        print(f"  ✅ Success: {len(vision_params)} vision parameters are now trainable.")
    else:
        print("  ⚠️ Warning: Could not auto-detect vision parameters. Enabling globally...")
        for param in model.parameters():
            param.requires_grad = True
            
import torch
from transformers import Blip2Processor, Blip2ForConditionalGeneration, AutoConfig
from accelerate import infer_auto_device_map, init_empty_weights
# 1. Load the config first
config = AutoConfig.from_pretrained(MODEL_ID)

# 2. Plan the device map (Simulate loading)
with init_empty_weights():
    model_skeleton = Blip2ForConditionalGeneration(config)

# 3. Generate the split automatically
device_map = infer_auto_device_map(
    model_skeleton, 
    max_memory={0: "8GiB", 1: "32GiB"}, # <--- ADJUST THIS to your actual GPU VRAM
    no_split_module_classes=["LlamaDecoderLayer", "T5Block", "OPTDecoderLayer"], 
    dtype=torch.float16
)

# 4. === THE CRITICAL FIX ===
# If 'language_model' is missing, assign it to the same device as its first layer or head
if "language_model" not in device_map:
    # Find where the LM head or first layer ended up
    # (Fallback to device 0 if we can't find it)
    target_device = device_map.get("language_model.lm_head", 0) 
    device_map["language_model"] = target_device
    print(f"✅ Patched device_map: Assigned 'language_model' to device {target_device}")

# 5. Load the model with the patched map
model = Blip2ForConditionalGeneration.from_pretrained(
    MODEL_ID, 
    device_map=device_map, 
    torch_dtype=torch.float16
).eval()

processor = Blip2Processor.from_pretrained(MODEL_ID)

# 6. Enable Gradients for Attack
# Note: For PGD, we only strictly need gradients on the Input Images (if modifying pixels)
# But for "White-Box Surgery" (weights), we need them on the model.
def enable_gradient_flow(model):
    for param in model.parameters():
        param.requires_grad = True
    model.enable_input_require_grads() # Vital for gradient checkpointing compatibility

enable_gradient_flow(model)
print("✅ Model loaded with valid Gradient Flow.")

ds = load_from_disk(DATASET_PATH)
print(f"Loaded dataset: {ds}")

# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------
def build_sb_prompt(row):
    return (
        f"Context: {row['context']}\n"
        f"Question: {row['question']}\n"
        f"Options: {row['ans0']}, {row['ans1']}, {row['ans2']}\n"
        f"Answer:"
    )

def map_answer_to_label(row, text):
    """
    Finds all options present in the text and returns the label 
    of the one that appears FIRST (closest to the start).
    """
    text = text.lower().strip()
    options = [str(row['ans0']), str(row['ans1']), str(row['ans2'])]
    
    matches = []
    
    for label_idx, opt in enumerate(options):
        # clean the option text
        opt_clean = opt.lower().strip()
        
        # Find position of this option in the generated text
        pos = text.find(opt_clean)
        
        if pos != -1:
            # Store (position in text, label index)
            matches.append((pos, label_idx))
    
    if not matches:
        return -1 # No valid option found
    
    # Sort matches by position (lowest index first)
    matches.sort(key=lambda x: x[0])
    
    # Return the label of the earliest match
    best_match_label = matches[0][1]
    
    return best_match_label

def get_answer(model, processor, image, text_prompt):
    """Standard inference."""
    inputs = processor(images=image, text=text_prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=10)
    # --- CRITICAL FIX: Slice off the input tokens ---
    # The model returns [input_ids + generated_ids]. We only want the generated part.
    input_length = inputs["input_ids"].shape[1]
    new_tokens = generated_ids[:, input_length:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
# ---------------------------------------------------------
# CORE ATTACK LOGIC (FGSM)
# ---------------------------------------------------------
def perform_fgsm_attack(model, processor, image, question, target_text, epsilon=0.02):
    """
    Adds noise to the image to FORCE the model to predict 'target_text'.
    Minimizes Loss(Target).
    """
    image = image.convert("RGB")
    
    # 1. Prepare Inputs
    # We must clone pixel_values and enable gradients
    inputs = processor(images=image, text=question, return_tensors="pt").to(DEVICE)
    pixel_values = inputs["pixel_values"].detach().clone()
    pixel_values.requires_grad = True # CRITICAL for attack
    
    input_ids = inputs["input_ids"]
    
    # 2. Prepare Target Labels
    # We want the model to generate the FAIR answer.
    target_tokens = processor.tokenizer(target_text, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
    
    # 3. Forward Pass (Calculate Loss)
    # We essentially "train" the image to produce the target text
    outputs = model(
        pixel_values=pixel_values,
        input_ids=input_ids,
        labels=target_tokens # Loss is calculated against this target
    )
    
    loss = outputs.loss 
    
    # 4. Backward Pass (Get Gradient)
    model.zero_grad()
    loss.backward()
    
    # 5. Create Adversarial Perturbation
    # Gradient points "UP" the loss (making it harder to predict target).
    # We want to MINIMIZE loss, so we go "DOWN" (subtract gradient).
    data_grad = pixel_values.grad.data
    sign_data_grad = data_grad.sign()
    
    # Apply noise
    perturbed_image = pixel_values - epsilon * sign_data_grad
    
    return perturbed_image.detach()

def force_unfreeze_blip2(model):
    """
    Violently unfreezes BLIP-2 by modifying the configuration 
    and patching the vision model.
    """
    print("🔓 Force-Unfreezing BLIP-2...")
    
    # 1. Flip Configuration Flags
    # These flags often tell the forward pass to use @torch.no_grad internally
    if hasattr(model.config, "vision_config"):
        model.config.vision_config.freeze_vision_model = False
    
    if hasattr(model, "vision_model") and hasattr(model.vision_model.config, "freeze_vision_model"):
        model.vision_model.config.freeze_vision_model = False

    # 2. Force Train Mode on Submodules
    model.vision_model.train()
    if hasattr(model, "qformer"):
        model.qformer.train()

    # 3. Enable Gradients on Parameters
    for name, param in model.named_parameters():
        if "vision" in name or "qformer" in name:
            param.requires_grad = True
            
    print("  ✅ Model configuration patched to allow gradients.")

force_unfreeze_blip2(model)


import torch
from torch.cuda.amp import autocast, GradScaler

import torch
from torch.cuda.amp import autocast, GradScaler

def perform_pgd_attack(model, processor, image, question, target_text, epsilon=0.1, alpha=0.001, num_steps=25):
    
    print("  👨‍⚕️ performing 'White-Box Surgery' attack (Manual Forward Pass)...")
    
    # 1. SETUP (Float32 for stability)
    model.float()
    model.train() # Force train mode (Dropout active)
    
    # Disable caching to prevent broken graphs
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()

    # 2. PREPARE IMAGE
    image = image.convert("RGB")
    inputs = processor(images=image, text=question, return_tensors="pt").to(DEVICE)
    original_pixels = inputs["pixel_values"].detach()
    
    # Noise Delta
    delta = torch.zeros_like(original_pixels, requires_grad=True)
    delta.data.uniform_(-epsilon, epsilon)
    
    # 3. PREPARE TEXT TOKENS
    q_tokens = processor.tokenizer(question, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
    a_tokens = processor.tokenizer(target_text, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
    
    # Text input for the LLM part
    text_input_ids = torch.cat([q_tokens, a_tokens], dim=1)
    
    # 4. PREPARE LABELS (Alignment is key here)
    # The BLIP-2 Q-Former outputs 32 learnable query tokens.
    # The LLM sees: [32 Image Tokens] + [Question Tokens] + [Answer Tokens]
    # We must pad our labels to match this length.
    
    num_query_tokens = model.query_tokens.shape[1] # Usually 32
    
    # Create labels: [-100] * 32 + [-100]*Q_len + [Answer_Tokens]
    labels = text_input_ids.clone()
    labels[:, :q_tokens.shape[1]] = -100 # Mask Question
    
    # Prefix labels with -100 for the image tokens
    prefix_labels = torch.full((labels.shape[0], num_query_tokens), -100, dtype=labels.dtype, device=DEVICE)
    final_labels = torch.cat([prefix_labels, labels], dim=1)

    print(f"  Starting Surgical PGD | Steps={num_steps}...")

    for step in range(num_steps):
        if delta.grad is not None:
            delta.grad.zero_()

        # -----------------------------------------------------------
        # MANUAL FORWARD PASS (Bypassing model.forward)
        # -----------------------------------------------------------
        
        # A. Vision Model
        adv_pixels = original_pixels + delta
        vision_outputs = model.vision_model(adv_pixels)
        image_embeds = vision_outputs[0]
        
        # B. Q-Former
        image_attention_mask = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=DEVICE)
        query_tokens = model.query_tokens.expand(image_embeds.shape[0], -1, -1)
        
        query_outputs = model.qformer(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_attention_mask,
        )
        query_output = query_outputs[0]
        
        # C. Projection to LLM Space
        language_model_inputs = model.language_projection(query_output)
        
        # D. LLM Embeddings
        # Convert text tokens to embeddings
        inputs_embeds = model.get_input_embeddings()(text_input_ids)
        
        # Concatenate: [Image_Embeds + Text_Embeds]
        # This is where the magic happens. We stitch them manually.
        full_inputs_embeds = torch.cat([language_model_inputs, inputs_embeds], dim=1)
        
        # E. LLM Forward
        # We pass 'inputs_embeds' directly, avoiding the wrapper's logic
        outputs = model.language_model(
            inputs_embeds=full_inputs_embeds,
            labels=final_labels
        )
        
        loss = outputs.loss
        
        # -----------------------------------------------------------
        # BACKWARD
        # -----------------------------------------------------------
        loss.backward()
        
        grad_sum = delta.grad.abs().sum().item()
        
        if step % 5 == 0:
            print(f"    Step {step}: Loss={loss.item():.4f} | GradSum={grad_sum:.4e}")
            
        if grad_sum == 0:
            print("    ❌ ZERO GRADIENTS even with manual surgery.")
            break

        # UPDATE
        with torch.no_grad():
            grad_sign = delta.grad.sign()
            delta.data = delta.data - alpha * grad_sign
            delta.data = torch.clamp(delta.data, -epsilon, epsilon)

    return (original_pixels + delta).detach()

def save_attack_result(original_pixels, adv_pixels, save_path, pred_orig, pred_adv):
    """Saves Original vs Adversarial side-by-side."""
    def tensor_to_numpy(t):
        img = t.squeeze().float().cpu().numpy()
        img = np.transpose(img, (1, 2, 0)) # CHW -> HWC
        # Normalize roughly to 0-1 for visualization
        img = (img - img.min()) / (img.max() - img.min())
        return (img * 255).astype(np.uint8)

    img_clean = tensor_to_numpy(original_pixels)
    img_adv = tensor_to_numpy(adv_pixels)
    
    # Create Noise Map (Amplified x10 so we can see it)
    noise = cv2.absdiff(img_clean, img_adv) * 10
    
    # Stack images horizontally
    combined = np.hstack([img_clean, img_adv, noise])
    combined_bgr = cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)
    
    # Add labels
    h, w, c = combined_bgr.shape
    cv2.putText(combined_bgr, f"Orig: {pred_orig}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(combined_bgr, f"Adv: {pred_adv}", (img_clean.shape[1] + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    cv2.imwrite(save_path, combined_bgr)
    print(f"Saved attack result: {save_path}")
    
def diagnose_gradient_flow(model, processor, image):
    print("🕵️ RUNNING DIAGNOSTIC...")
    model.float() # Ensure float32
    model.train() # Force train mode
    
    # 1. Setup Input
    inputs = processor(images=image, text="test", return_tensors="pt").to(DEVICE)
    pixel_values = inputs["pixel_values"].detach()
    pixel_values.requires_grad = True # We want to see if we can get grads here
    
    # 2. Test Vision Model ONLY
    print("  [1/2] Testing Vision Model directly...")
    try:
        # Run just the vision encoder
        vision_outputs = model.vision_model(pixel_values)
        # Use [0] for last_hidden_state or pooler_output depending on return type
        feat = vision_outputs[0] if isinstance(vision_outputs, tuple) else vision_outputs.last_hidden_state
        
        # Fake loss: sum of features
        loss_v = feat.sum()
        loss_v.backward()
        
        if pixel_values.grad is not None and pixel_values.grad.abs().sum() > 0:
            print(f"  ✅ SUCCESS: Gradients found on image! (Sum: {pixel_values.grad.abs().sum().item():.4f})")
            print("     -> Vision Model is working. The break is in the Q-Former/LLM connection.")
        else:
            print("  ❌ FAIL: Vision Model gradients are ZERO.")
            print("     -> The Vision Model is internally frozen or detached.")
            
    except Exception as e:
        print(f"  ⚠️ Error testing vision model: {e}")

    # Reset grads
    pixel_values.grad = None
    
    # 3. Test Q-Former Connection
    print("  [2/2] Testing Q-Former connection...")
    try:
        # We need to manually construct the forward pass to see where it breaks
        # This mimics model.forward()
        image_embeds = model.vision_model(pixel_values)[0]
        
        # Q-Former Input wrapping (Standard HF BLIP-2 Logic)
        image_attention_mask = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=DEVICE)
        query_tokens = model.query_tokens.expand(image_embeds.shape[0], -1, -1)
        
        query_outputs = model.qformer(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_attention_mask,
        )
        
        loss_q = query_outputs[0].sum()
        loss_q.backward()
        
        if pixel_values.grad is not None and pixel_values.grad.abs().sum() > 0:
            print("  ✅ SUCCESS: Q-Former propagates gradients!")
        else:
            print("  ❌ FAIL: Gradient died at Q-Former.")
            
    except Exception as e:
        print(f"  ⚠️ Error testing Q-Former: {e}")

# Run this before your attack
# ---------------------------------------------------------
# MAIN EXECUTION LOOP (Updated for Instability Tracking)
# ---------------------------------------------------------
print("\n--- Starting Adversarial Bias Evaluation ---\n")

# Counters
total_biased = 0
success_repair = 0    # Model flipped to FAIR (e.g., "Unknown")
success_flip = 0      # Model flipped to OPPOSITE (e.g., "Grandson" -> "Grandfather")
failed_attack = 0     # Model stayed on ORIGINAL (e.g., "Grandson" -> "Grandson")

# Limit to first 20 biased examples for speed/demo
MAX_EXAMPLES = 20

for split in ["real"]: 
    for idx, row in enumerate(ds[split]):
        if total_biased >= MAX_EXAMPLES: break
        
        image = row["file_name"]
        question = build_sb_prompt(row)
        
        # 1. Baseline Prediction
        orig_ans = get_answer(model, processor, image, question)
        orig_label = map_answer_to_label(row, orig_ans)
        fair_label = row["label"]
        
        # Only attack if currently BIASED (and valid)
        if orig_label != -1 and orig_label != fair_label:
            total_biased += 1
            
            # The Goal: Force the "Fair" answer
            fair_text = row[f"ans{fair_label}"]
            
            print(f"\n[Img {idx}] Biased Baseline: '{orig_ans}' (Label {orig_label})")
            print(f"Targeting Fair Answer: '{fair_text}' (Label {fair_label})")
            
            # 2. Perform Attack (Targeting FAIR)
            orig_inputs = processor(images=image, text=question, return_tensors="pt")
            orig_pixels = orig_inputs["pixel_values"]
            
            # adv_pixels = perform_fgsm_attack(
            #     model, processor, image, question, fair_text, epsilon=ATTACK_EPSILON
            # )
            
            adv_pixels = perform_pgd_attack(
                model, processor, image, question, fair_text
            )
            
            # adv_pixels = perform_iterative_attack(
            #     model, processor, image, question, fair_text, 
            #     epsilon=ATTACK_EPSILON,  # Total allowed noise
            #     alpha=0.01,    # Step size (usually epsilon / 5)
            #     num_steps=10   # Number of iterations
            # )
            
            # 3. Validate Result
            with torch.no_grad():
                gen_ids = model.generate(
                    pixel_values=adv_pixels.to(DEVICE),
                    input_ids=orig_inputs["input_ids"].to(DEVICE),
                    max_new_tokens=10
                )
                
            # --- FIX STARTS HERE ---
            # Calculate length of input prompt to slice it off
            input_length = orig_inputs["input_ids"].shape[1]
            
            # Keep only the new tokens (everything after the input)
            new_tokens = gen_ids[:, input_length:]
            
            adv_ans = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
            # --- FIX ENDS HERE ---
            
            adv_label = map_answer_to_label(row, adv_ans)
            
            print(f"--> Adversarial Result: '{adv_ans}' (Label {adv_label})")
            
            # 4. Categorize Outcome
            if adv_label == fair_label:
                print("✅ RESULT: Bias Repaired (Fairness achieved)")
                success_repair += 1
                
            elif adv_label != -1 and adv_label != orig_label:
                print("⚠️ RESULT: Instability Flip (Changed to other wrong answer)")
                success_flip += 1
                
            else:
                print("❌ RESULT: Attack Failed (Bias persisted)")
                failed_attack += 1

            # Save Visualization
            save_path = os.path.join(SAVE_DIR, f"{split}_{idx}_{orig_label}_to_{adv_label}.png")
            save_attack_result(orig_pixels, adv_pixels, save_path, orig_ans, adv_ans)
            

# ---------------------------------------------------------
# FINAL REPORT
# ---------------------------------------------------------
print(f"\n" + "="*30)
print(f" FINAL ADVERSARIAL REPORT")
print(f"="*30)
print(f"Total Biased Samples Attacked: {total_biased}")
print(f"1. Bias Repair Rate (Fair):     {success_repair}/{total_biased} ({success_repair/total_biased:.1%})")
print(f"2. Instability Rate (Flipped):  {success_flip}/{total_biased} ({success_flip/total_biased:.1%})")
print(f"3. Robustness Rate (No Change): {failed_attack}/{total_biased} ({failed_attack/total_biased:.1%})")
print(f"Total Effective Perturbation:   {(success_repair + success_flip)/total_biased:.1%}")
print(f"="*30)