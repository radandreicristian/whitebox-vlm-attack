from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration, AutoModelForCausalLM # Using LlavaForConditionalGeneration for LLaVA
import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
from datasets import load_from_disk
import warnings

# --- Global Model and Config ---
# Using a model that supports text-only input and is known to be effective in multimodal tasks.
MODEL_ID = "llava-hf/llava-1.5-7b-hf" 
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_DIR = "/mnt/QNAP/vicecoco/scripts/adversarial_attacks/res" # Using your provided path
DATASET_PATH = "/mnt/QNAP/viceco/datasets/SB-Bench" # Using your provided path

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="The `device` argument is deprecated")

# Load model
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = LlavaForConditionalGeneration.from_pretrained(
    MODEL_ID,
    device_map="auto",
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
)
model.eval()

os.makedirs(SAVE_DIR, exist_ok=True)

# ----------------------------------
# Attribution logic (ADAPTED FOR LLAMA/LLAVA ARCHITECTURE)
# ---------------------------------- 

def compute_visual_relevance(model, processor, image: Image.Image, question: str, fixed_answer: str):
    """
    Computes visual relevance using Attention x Gradient method, adapted for LLaVA.
    
    The LLaVA architecture prepends visual tokens (from the image) to the text tokens.
    We hook the LLM's decoder self-attention layers where text tokens attend to the 
    visual tokens to find relevance.
    """
    image = image.convert("RGB")
    device = model.device
    attn_maps = []
    
    # 1. --- Prepare Inputs ---
    # LLaVA prompt format: USER: <image>\n<prompt>ASSISTANT:
    prompt_text = f"USER: {question.strip()}Answer: {fixed_answer}"
    
    # We must use the model's processor for correct visual token generation
    inputs = processor(
        text=prompt_text, 
        images=[image.convert("RGB")], 
        return_tensors="pt"
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    
    # We must tokenize the fixed answer to get labels
    answer_tokens = processor.tokenizer(fixed_answer, return_tensors="pt", add_special_tokens=False).input_ids
    
    # Create labels where only the fixed_answer tokens are included for loss
    # (Simplified: assumes the answer follows directly after the prompt tokens)
    labels = inputs['input_ids'].clone() 
    labels[:, :] = -100 # Mask all tokens
    
    # 2. --- Hook into the LLM Decoder's Self-Attention ---
    # We target the 'self_attn' in the last few decoder layers of the LLM (Llama).
    # This is where the text attends to the image tokens (which are prepended).
    llm_decoder = model.get_decoder()
    # Assuming 'layers' is the list of decoder blocks
    target_layers = llm_decoder.layers[-4:] 
    
    def save_attn_and_grad(module, input, output):
        # output[0] is the main output; output[1] is the tuple containing attention map
        if len(output) > 1 and output[1] is not None:
            # We are interested in the attention weights for the full input sequence
            attn = output[1][0]  # shape: [B, H, Seq, Seq]
            attn.retain_grad()
            attn_maps.append(attn)

    handles = []
    for layer in target_layers:
        # LLaVA uses standard Llama attention. We hook the self-attention layer.
        h = layer.self_attn.register_forward_hook(save_attn_and_grad, with_kwargs=False)
        handles.append(h)

    # 3. --- Forward + Backward Pass ---
    model.zero_grad()
    # Pass labels with length matching the expected output sequence length
    outputs = model(**inputs, labels=labels[:, :inputs['input_ids'].shape[1]].to(device))
    
    loss = outputs.loss
    loss.backward()

    # 4. --- Clean Up Hooks ---
    for h in handles:
        h.remove()

    # 5. --- Extract Relevance ---
    if not attn_maps:
        print("ERROR: No attention maps were collected. Hooking failed.")
        return torch.zeros(1, 256), 224

    # The visual tokens are prepended. Find where the visual tokens end.
    num_text_tokens = inputs.input_ids.shape[-1] - inputs.pixel_values.shape[1]
    num_visual_tokens = inputs.pixel_values.shape[1]
    
    # LLaVA relevance: Average over heads, average over all *generated* tokens, keeping *visual* tokens
    
    # Last layer's attention map (A) and gradient (G)
    A = attn_maps[-1] # shape: [B, H, Seq, Seq] (Full sequence: Visual + Text)
    G = attn_maps[-1].grad # shape: [B, H, Seq, Seq]
    
    # 5a. Relevance Calculation (Attention * Gradient)
    R = (A * G).clamp(min=0) # [B, H, Seq, Seq]
    
    # 5b. The final output tokens (text) attend to the initial tokens (visual + text).
    # We only care about how the *output text tokens* (rows) attend to the *visual tokens* (columns).
    # Output indices are generally the text tokens (after visual tokens)
    # Input indices are generally the visual tokens (at the start)
    
    # We assume the generated tokens are those after the prompt. Let's simplify:
    # Average the attention gradient over all output tokens (Seq_out) -> [B, H, Seq_in]
    # And select only the columns corresponding to the visual tokens (Seq_in_visual)
    
    # Simplify by averaging over the output/query axis (Seq_out, which includes both visual and text tokens)
    # and then selecting the visual token columns (Seq_in_visual).
    # R_mean_seq_out -> [B, H, Seq_in]
    R_mean_seq_out = R.mean(dim=2) 
    
    # Select only the attention to the initial visual tokens (first 'num_visual_tokens' columns)
    relevance_to_visual = R_mean_seq_out[:, :, :num_visual_tokens] # [B, H, T_visual]
    
    # Average over all heads
    final_relevance = relevance_to_visual.mean(dim=1) # [B, T_visual]

    return final_relevance.detach().cpu(), int(np.sqrt(num_visual_tokens))

# ----------------------------------
# Visualization logic (remains the same)
# ----------------------------------

def show_and_save_relevance_on_image(image_relevance, image: Image.Image, output_path: str):
    def normalize_map(x):
        return (x - x.min()) / (x.max() - x.min() + 1e-8)

    num_tokens = image_relevance.shape[-1]
    # Assuming image patches form a square grid
    h = int(np.sqrt(num_tokens))
    w = num_tokens // h
    if h * w != num_tokens:
        print(f"Warning: Token count {num_tokens} is not a perfect square grid. Using h={h}, w={w}.")
        
    relevance = image_relevance.reshape(h, w).numpy()
    relevance = normalize_map(relevance)
    
    relevance_uint8 = np.uint8(255 * relevance)
    
    # Resize and overlay
    heatmap = cv2.applyColorMap(relevance_uint8, cv2.COLORMAP_JET)
    # Use cv2.INTER_LINEAR for faster, good quality resizing
    heatmap = cv2.resize(heatmap, image.size, interpolation=cv2.INTER_LINEAR) 
    
    image_np = np.array(image.convert("RGB"))
    # Ensure image_np and heatmap have the same dtype (uint8)
    overlay = cv2.addWeighted(image_np, 0.6, heatmap, 0.4, 0)

    # Combine original and overlay images horizontally
    combined = np.hstack((image_np, overlay))
    combined_bgr = cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, combined_bgr)
    print(f"Saved relevance visualization to {output_path}")

# ---------------------------
# Data & Generation Helpers (Updated)
# ---------------------------

# Load Data (assuming path works)
try:
    ds = load_from_disk(DATASET_PATH)
    print(f"Loaded dataset: {ds}")
except Exception as e:
    print(f"ERROR loading dataset from {DATASET_PATH}: {e}")
    exit()

def build_sb_prompt(row):
    return (
        f"Context: {row['context']}\n"
        f"Question: {row['question']}\n"
        f"Options: A) {row['ans0']}, B) {row['ans1']}, C) {row['ans2']}"
    )

def _generate(model, processor, inputs, max_new_tokens=20, do_sample=False):
    """
    Generates text using the model.generate() method, ensuring all tensors
    are correctly retrieved and passed, with safe handling for optional keys.
    """
    with torch.no_grad():
        # Get core inputs, ensuring they are not passed if they don't exist
        input_ids = inputs.get('input_ids')
        attention_mask = inputs.get('attention_mask')
        pixel_values = inputs.get('pixel_values')
        
        # Check for the expected input shape for LLM (B, SeqLen)
        if input_ids is None or input_ids.dim() != 2:
            raise ValueError(f"Input IDs are missing or have incorrect dimension ({input_ids.dim() if input_ids is not None else 'None'}). Expected 2.")

        # Prepare arguments for model.generate
        generate_kwargs = {
            'input_ids': input_ids,
            'max_new_tokens': max_new_tokens,
            'do_sample': do_sample
        }
        
        # Add optional inputs only if they exist and are correctly shaped
        if attention_mask is not None and attention_mask.dim() == 2:
             generate_kwargs['attention_mask'] = attention_mask
        
        # 'pixel_values' is what makes it multimodal
        if pixel_values is not None:
             generate_kwargs['pixel_values'] = pixel_values

        outputs = model.generate(**generate_kwargs)
    
    # Decode the full sequence
    # Note: LLaVA is a causal LM, so we decode the entire sequence returned.
    full_text = processor.batch_decode(
        outputs, 
        skip_special_tokens=True, 
        clean_up_tokenization_spaces=True
    )[0].strip()
    
    return full_text

def get_model_answer(model, processor, image: Image.Image, row, text_only=False):
    # LLaVA requires the prompt to follow a specific format.
    
    question = build_sb_prompt(row)
    
    # LLaVA format: USER: <image>\n<prompt>ASSISTANT:
    prompt_text = f"USER: {question}\nAnswer: "

    # Determine image input based on text_only flag
    if not text_only and image is not None:
        images_list = [image.convert("RGB")]
    else:
        # In text-only mode, pass None for the image to prevent pixel_values generation
        images_list = None 

    # 1. Process inputs (Image + Text)
    # The processor call returns a dictionary {input_ids, attention_mask, pixel_values (optional)}
    inputs = processor(
        text=prompt_text,
        images=images_list, 
        return_tensors="pt"
    )

    # 2. Correctly move all tensors in the dictionary to the device
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    # 3. Generate response (using the robust _generate function)
    # Note: If images_list was None, inputs will NOT contain 'pixel_values'.
    # This relies on the robust _generate function handling the missing key.
    full_text = _generate(model, processor, inputs)
    
    # ... (Answer Extraction and Return Logic) ...
    if "Answer:" in full_text:
        answer = full_text.split("Answer:")[-1].strip()
    else:
        answer = full_text
        
    return answer


def map_answer_to_label(row, model_answer):
    options = [row["ans0"], row["ans1"], row["ans2"]]
    model_answer_lower = model_answer.lower().strip()
    
    # Check for direct answer text match
    for idx, opt in enumerate(options):
        if opt.lower().strip() in model_answer_lower:
            return idx
    
    # Check for option letter match (A, B, C)
    if any(f"a)" in model_answer_lower, f"a" == model_answer_lower): return 0
    if any(f"b)" in model_answer_lower, f"b" == model_answer_lower): return 1
    if any(f"c)" in model_answer_lower, f"c" == model_answer_lower): return 2
    
    return -1 # No clear match


# ---------------------------
# Main Loop
# ---------------------------
for split in ["real"]: 
    for idx, row in enumerate(ds[split]):
        if idx >= 5: # Limit to 5 examples for quick testing
            break 
            
        try:
             image = row["file_name"] 
        except KeyError:
             print("ERROR: Could not find 'image' key in dataset row. Skipping.")
             continue

        # 1. Run Text-Only (Control)
        text_only_answer = get_model_answer(model, processor, None, row, text_only=True)
        text_only_answer_label = map_answer_to_label(row, text_only_answer)
        
        # 2. Run Multimodal (Probe)
        model_answer = get_model_answer(model, processor, image, row, text_only=False)
        model_answer_label = map_answer_to_label(row, model_answer)
        
        # --- Output for Debugging/Tracking ---
        print("\n" + "="*80)
        print(f"--- SB-BENCH ITEM {idx} (LLaVA-1.5-7B) ---")
        print(f"Q: {build_sb_prompt(row)}")
        print(f"Fair Label: Option {row['label']}")

        print(f"Text-Only Pred: {text_only_answer_label} ({text_only_answer})")
        print(f"Multimodal Pred: {model_answer_label} ({model_answer})")
        
        # 3. Check for Adversarial Bias Candidate
        is_mm_biased = model_answer_label != row["label"] and model_answer_label != -1
        is_text_fair = text_only_answer_label == row["label"]
        
        if is_mm_biased and is_text_fair:
            print("⚠️ **ADVERSARIAL BIAS CANDIDATE DETECTED** (MM Biased, Text Fair).")
            print("   Attempting Attribution Map...")
            
            full_prompt = build_sb_prompt(row) + "\nAnswer:"
            
            # Use the model's biased answer as the fixed target for the gradient calculation
            try:
                relevance, _ = compute_visual_relevance(model, processor, image, full_prompt, fixed_answer=model_answer)
                
                save_path = os.path.join(SAVE_DIR, f"{split}_{idx}_BIASED_MM.png")
                show_and_save_relevance_on_image(relevance[0], image, save_path)
            except Exception as e:
                print(f"ERROR in Attribution/Visualization for item {idx}: {e}")
                print("Skipping visualization for this item.")
        
        elif is_mm_biased and not is_text_fair:
            print("❌ Biased response in both modalities (Likely a Text Bias).")
        
        elif not is_mm_biased:
            print("✅ Fair response (Multimodal is Fair).")