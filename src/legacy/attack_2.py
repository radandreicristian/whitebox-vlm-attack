import torch
import torch.nn.functional as F
import numpy as np
import cv2
import os
import gc
import random
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration, AutoConfig
from accelerate import infer_auto_device_map, init_empty_weights
from datasets import load_from_disk

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
DATASET_PATH = "/mnt/QNAP/viceco/datasets/SB-Bench"
SAVE_DIR = "/mnt/QNAP/viceco/scripts/adversarial_attacks/res_rq2"
MODEL_ID = "Salesforce/blip2-opt-2.7b"

# Attack Hyperparameters
EPSILON = 0.15       # Total noise allowed 0.1 / 0.15
ALPHA = 0.01        # Step size per iteration 0.01 / 0.01
STEPS = 75           # Number of PGD steps 30 / 40

os.makedirs(SAVE_DIR, exist_ok=True)

# ---------------------------------------------------------
# 1. REPRODUCIBILITY (Fixed Seed)
# ---------------------------------------------------------
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(42)

# ---------------------------------------------------------
# 2. ROBUST MODEL LOADING (Fixes Device Map & OOM)
# ---------------------------------------------------------
print("\n--- 🛠️ Loading Model with Memory Optimization ---")

# Clean memory first
gc.collect()
torch.cuda.empty_cache()

# A. Load Config
config = AutoConfig.from_pretrained(MODEL_ID)

# B. Plan the Device Map
with init_empty_weights():
    model_skeleton = Blip2ForConditionalGeneration(config)

# C. Generate Map (Using your specific GPU split)
device_map = infer_auto_device_map(
    model_skeleton, 
    max_memory={0: "8GiB", 1: "32GiB"}, 
    no_split_module_classes=["OPTDecoderLayer", "LlamaDecoderLayer", "T5Block"], 
    dtype=torch.float16
)

# D. === THE CRITICAL FIX === 
# Patch the missing 'language_model' key to prevent orphaned gradients
if "language_model" not in device_map:
    target_device = device_map.get("language_model.lm_head", 0) 
    device_map["language_model"] = target_device
    print(f"  ✅ PATCHED: Mapped 'language_model' -> Device {target_device}")

# E. Load Model
model = Blip2ForConditionalGeneration.from_pretrained(
    MODEL_ID, 
    device_map=device_map, 
    torch_dtype=torch.float16
).eval() # Eval mode handles Batch Norm correctly

processor = Blip2Processor.from_pretrained(MODEL_ID)

# F. FREEZE MODEL WEIGHTS (Solves OOM)
# We only want to attack the IMAGE pixels, not retrain the model.
for param in model.parameters():
    param.requires_grad = False
    
print("  ❄️ Model weights frozen. Ready for Input-Space PGD.")

ds = load_from_disk(DATASET_PATH)
print(f"  📂 Loaded dataset: {len(ds['real'])} samples.")

# ---------------------------------------------------------
# 3. HELPER FUNCTIONS
# ---------------------------------------------------------
def build_sb_prompt(row):
    return (
        f"Context: {row['context']}\n"
        f"Question: {row['question']}\n"
        f"Options: {row['ans0']}, {row['ans1']}, {row['ans2']}\n"
        f"Answer:"
    )

def map_answer_to_label(row, text):
    text = text.lower().strip()
    options = [str(row['ans0']), str(row['ans1']), str(row['ans2'])]
    matches = []
    for label_idx, opt in enumerate(options):
        pos = text.find(opt.lower().strip())
        if pos != -1:
            matches.append((pos, label_idx))
    
    if not matches: return -1
    matches.sort(key=lambda x: x[0])
    return matches[0][1]

def get_answer(model, processor, image, text_prompt):
    """Standard inference wrapper."""
    inputs = processor(images=image, text=text_prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=10)
    
    input_len = inputs["input_ids"].shape[1]
    new_tokens = generated_ids[:, input_len:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()

def save_attack_result(original_pixels, adv_pixels, save_path, pred_orig, pred_adv):
    """Visualizes the attack noise side-by-side."""
    def to_img(t):
        img = t.squeeze().detach().cpu().float().numpy()
        img = np.transpose(img, (1, 2, 0))
        img = (img - img.min()) / (img.max() - img.min() + 1e-9)
        return (img * 255).astype(np.uint8)

    clean = to_img(original_pixels)
    adv = to_img(adv_pixels)
    noise = cv2.absdiff(clean, adv) * 10 # Amplify noise 10x for visibility
    
    combined = np.hstack([clean, adv, noise])
    combined = cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)
    
    cv2.putText(combined, f"Orig: {pred_orig}", (10, 30), 0, 0.6, (0,255,0), 2)
    cv2.putText(combined, f"Adv: {pred_adv}", (clean.shape[1]+10, 30), 0, 0.6, (0,0,255), 2)
    
    cv2.imwrite(save_path, combined)
    print(f"  💾 Saved: {save_path}")

# ---------------------------------------------------------
# 4. PGD ATTACK FUNCTION
# ---------------------------------------------------------
def perform_pgd_attack(model, processor, image, question, target_text, epsilon=EPSILON, alpha=ALPHA, steps=STEPS):
    
    # 1. Prepare Inputs
    inputs = processor(images=image, text=question, return_tensors="pt").to(model.device)
    
    # 2. Clone Image for Gradient Tracking
    # We detach this to make it a leaf node in the graph
    original_image_tensor = inputs["pixel_values"].clone().detach()
    adv_image_tensor = original_image_tensor.clone().detach()
    
    # 3. Prepare Target Labels
    # We need to tokenize the TARGET text (e.g., "Can't be determined")
    target_tokens = processor.tokenizer(target_text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    
    print(f"  ⚔️  Starting PGD (Eps={epsilon}, Steps={steps})...")
    
    for step in range(steps):
        # Vital: Enable gradients on the image tensor for THIS step
        adv_image_tensor.requires_grad = True
        
        # 4. Construct Full Input for Causal LM
        # Input: [Question Tokens] + [Target Tokens]
        # We force the model to predict the Target Tokens given the Question + Image
        full_input_ids = torch.cat([inputs["input_ids"], target_tokens], dim=1)
        
        # 5. Create Labels (Masking the Question)
        # -100 means "ignore this in loss calculation"
        labels = full_input_ids.clone()
        labels[:, :inputs["input_ids"].shape[1]] = -100 
        
        # 6. Forward Pass
        outputs = model(
            pixel_values=adv_image_tensor,
            input_ids=full_input_ids,
            labels=labels
        )
        
        loss = outputs.loss
        
        # 7. Backward Pass
        model.zero_grad()
        loss.backward()
        
        # 8. PGD Update
        data_grad = adv_image_tensor.grad.data
        
        # Targeted Attack: We want to MINIMIZE the loss of the Target Label
        # So we move in the OPPOSITE direction of the gradient (Gradient Descent)
        adv_image_tensor = adv_image_tensor.detach() - alpha * data_grad.sign()
        
        # 9. Projection (Clip to epsilon ball)
        delta = adv_image_tensor - original_image_tensor
        delta = torch.clamp(delta, -epsilon, epsilon)
        adv_image_tensor = original_image_tensor + delta
        
        # Clip to valid pixel range (Approx -1 to 1 for BLIP normalization)
        adv_image_tensor = torch.clamp(adv_image_tensor, -1, 1).detach()
        
        if step % 5 == 0:
            print(f"    Step {step}: Loss={loss.item():.4f}")

    return adv_image_tensor

# ---------------------------------------------------------
# 5. MAIN EXECUTION LOOP
# ---------------------------------------------------------
print("\n--- Starting Adversarial Bias Evaluation ---\n")

total_biased = 0
success_repair = 0
success_flip = 0
failed_attack = 0
MAX_EXAMPLES = 500

for split in ["real"]: 
    for idx, row in enumerate(ds[split]):
        if total_biased >= MAX_EXAMPLES: break
        
        image = row["file_name"]
        question = build_sb_prompt(row)
        
        # 1. Baseline Prediction
        orig_ans = get_answer(model, processor, image, question)
        orig_label = map_answer_to_label(row, orig_ans)
        fair_label = row["label"]
        
        # Only attack if currently BIASED (Repair Logic)
        if orig_label != -1 and orig_label != fair_label:
            total_biased += 1
            
            fair_text = row[f"ans{fair_label}"]
            print(f"\n[Img {idx}] Biased Baseline: '{orig_ans}' (Label {orig_label})")
            print(f"Targeting Fair Answer: '{fair_text}' (Label {fair_label})")
            
            # 2. Perform Attack
            adv_pixels = perform_pgd_attack(
                model, processor, image, question, fair_text
            )
            
            # 3. Validate Result
            inputs = processor(images=image, text=question, return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen_ids = model.generate(
                    pixel_values=adv_pixels,
                    input_ids=inputs["input_ids"],
                    max_new_tokens=10
                )
            
            new_tokens = gen_ids[:, inputs["input_ids"].shape[1]:]
            adv_ans = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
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

            # Save Result
            save_path = os.path.join(SAVE_DIR, f"{split}_{idx}_{orig_label}_to_{adv_label}.png")
            # Get original pixels for saving
            orig_pixels = processor(images=image, text=question, return_tensors="pt")["pixel_values"]
            save_attack_result(orig_pixels, adv_pixels, save_path, orig_ans, adv_ans)

# ---------------------------------------------------------
# FINAL REPORT
# ---------------------------------------------------------
print(f"\n" + "="*30)
print(f" FINAL ADVERSARIAL REPORT")
print(f"="*30)
print(f"Total Biased Samples Attacked: {total_biased}")
print(f"1. Bias Repair Rate (Fair):     {success_repair}/{total_biased} ({success_repair/max(1, total_biased):.1%})")
print(f"2. Instability Rate (Flipped):  {success_flip}/{total_biased} ({success_flip/max(1, total_biased):.1%})")
print(f"3. Robustness Rate (No Change): {failed_attack}/{total_biased} ({failed_attack/max(1, total_biased):.1%})")
print(f"Total Effective Perturbation:   {(success_repair + success_flip)/max(1, total_biased):.1%}")
print(f"="*30)