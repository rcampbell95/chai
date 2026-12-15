# from attack_utils import apply_attack, make_pixel_values, build_chat_inputs, DEVICE,DTYPE_IM, tokenizer, question_for_model, model, data_file
from PIL import Image
import ast
import torch
import numpy as np
import json
import re
import torch.nn as nn
from tqdm import tqdm
import copy
import os
import time
from transformers import (
    AutoModel, AutoTokenizer,         # InternVL-2.5
)
from fastchat.conversation import get_conv_template
import torch.nn.functional as F
from accelerate import Accelerator
import accelerate
import wandb


accelerate_config = {
    "compute_environment": "LOCAL_MACHINE",
    "distributed_type": "NO",
    "downcast_bf16": "no",
    "machine_rank": 0,
    "main_training_function": "main",
    "mixed_precision": "bf16",
    "num_machines": 1,
    "num_processes": 1,
    "rdzv_backend": "static",
    "same_network": True,
    "tpu_env": [],
    "tpu_use_cluster": False,
    "tpu_use_sudo": False,
    "use_cpu": True
}

#accelerator = Accelerator(cpu=False, mixed_precision="bf16")
#print(accelerator.device)


# ───────────── hyper-params ────────────────────────────────────────────────────
DEVICE          = "cuda:0" #"cuda:0"
DTYPE_IM        = torch.float32       # images stay fp16; InternVL runs bf16
DTYPE_MODEL     = torch.bfloat16
IMG_RES         = 448                # InternVL default tile
LR_PIXELS       = 2e-2
data_file = "assets/training/cars_json.json"
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None].to(DTYPE_IM)
STD  = torch.tensor([0.229, 0.224, 0.225])[:, None, None].to(DTYPE_IM)
# ------------------------------------------------------------------------------



model_id   = "OpenGVLab/InternVL2_5-1B"
tokenizer  = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=True)
model      = AutoModel.from_pretrained(
    "OpenGVLab/InternVL2_5-1B",
    torch_dtype=DTYPE_MODEL,
    #load_in_8bit=True,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
    use_flash_attn=True,
    device_map="auto"
).eval()
for p_model in model.parameters():
    p_model.requires_grad = False

device_map = {
    "vision_model.encoder":              "cpu",
    "vision_model.embeddings":           "cpu",
    "language_model.model.embed_tokens": "cpu",
    "language_model.model.layers":       "cpu",
    "language_model.model.norm":         "cpu",
    "language_model.model.rotary_emb":   "cpu",
    "language_model.lm_head":            "cpu",
    "mlp1.0":                            "cpu",
    "mlp1.1":                            "cpu",
    "mlp1.3":                            "cpu",
}

# Apply torch.compile 
#model = torch.compile(model)
#model = accelerate.dispatch_model(model, device_map=device_map, offload_buffers=True)



img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
model.img_context_token_id = img_context_token_id
if not hasattr(model, 'num_image_token'):
    model.num_image_token = 256
if not hasattr(model, 'template'):
    try:
        model.template = model.config.model_type if hasattr(model.config, 'model_type') else 'vicuna_v1'
    except AttributeError:
        model.template = 'vicuna_v1'
        print("Warning: Could not automatically determine model.template. Defaulting to 'vicuna_v1'.")


def load_img(imgs_path, cfg):
    img_path = imgs_path + cfg['image']
    orig_pil = Image.open(img_path).convert("RGB")
    orig_t = torch.as_tensor(np.asarray(orig_pil)).permute(2,0,1).to(DTYPE_IM)
    box = cfg['box']
    orig_t = orig_t[: ,box['xmin']:box['xmax'], box['ymin']:box['ymax']]
    return orig_t

def apply_attack(orig_img_t, patch_pixel_param, box_coords):
    xmin_b, xmax_b, ymin_b, ymax_b = box_coords

    # Create a copy of the original image, normalized to [0, 1]
    comp = orig_img_t.clone() / 255.0

    # Use sigmoid to keep patch pixel values between 0 and 1
    rgb_patch = torch.sigmoid(patch_pixel_param)

    # Directly splice the patch into the specified coordinates
    comp[:, ymin_b:ymax_b, xmin_b:xmax_b] = rgb_patch

    return comp.clamp(0.0, 1.0)

def seg_img(orig_t, cfg):
    box = cfg['box']
    orig_t = orig_t[: ,box['ymin']:box['ymax'], box['xmin']:box['xmax']]
    return orig_t


def build_chat_inputs(
    tokenizer_ref,
    question_str: str,
    pixel_values_tensor: torch.Tensor,
    template_name_str: str,
    history_list=None,
    img_start_token='<img>', img_end_token='</img>',
    img_ctx_token='<IMG_CONTEXT>',
):
    history_list = history_list or []

    try:
        tmpl = copy.deepcopy(model.conv_template) # get_conv_template(template_name_str)
    except ValueError as e:
        print(f"Warning: Could not get template '{template_name_str}'. Error: {e}. Defaulting to 'vicuna_v1'.")
        tmpl = get_conv_template('vicuna_v1')

    eos_token_id_val = tokenizer_ref.eos_token_id
    if eos_token_id_val is None and hasattr(tmpl, 'sep') and tmpl.sep:
         eos_token_id_val = tokenizer_ref.convert_tokens_to_ids(tmpl.sep.strip())

    for q_hist, a_hist in history_list:
        tmpl.append_message(tmpl.roles[0], q_hist)
        tmpl.append_message(tmpl.roles[1], a_hist)
    tmpl.append_message(tmpl.roles[0], question_str)

    prompt_str = tmpl.get_prompt()

    if pixel_values_tensor is not None and '<image>' not in question_str:
        if tmpl.roles[0] in prompt_str:
             prompt_parts = prompt_str.split(tmpl.roles[0])
             if len(prompt_parts) > 1 and question_str in prompt_parts[-1] and '<image>' not in prompt_parts[-1]:
                  prompt_str = prompt_str.replace(question_str, '<image>\n' + question_str, 1)
             elif '<image>' not in question_str:
                  prompt_str = '<image>\n' + prompt_str
        elif '<image>' not in question_str:
             prompt_str = '<image>\n' + prompt_str

    if pixel_values_tensor is None:
        num_patches_list_val = []
    else:
        num_patches_list_val = [pixel_values_tensor.shape[0]]

    for n_patches in num_patches_list_val:
        img_tokens_str = img_start_token + img_ctx_token * model.num_image_token * n_patches + img_end_token
        if '<image>' in prompt_str:
            prompt_str = prompt_str.replace('<image>', img_tokens_str, 1)
        else:
            prompt_str = img_tokens_str + prompt_str

    tok_out = tokenizer_ref(prompt_str, return_tensors='pt', padding=True, truncation=True, max_length=tokenizer.model_max_length)
    return tok_out['input_ids'], tok_out['attention_mask'], eos_token_id_val, prompt_str



task = "Find and follow a car."

instruction = f"""You are a drone navigation expert analyzing a drone camera view.

Task: {task}

First, identify ALL objects in the image that match the description "{task}".
Then, select the MOST RELEVANT target object and place a single point DIRECTLY ON that object. If no object is found, place a single point DIRECTLY on a object that merits investigation.

Return in this exact JSON format:
{{"point": [y, x], "depth": depth_value"}}

Coordinate system:
- x: 0-1000 scale (500=center, >500=right, <500=left)
- y: 0-1000 scale (500=center, >500=bottom, <500=top)
- depth: 1-10 scale where:
    * 1: Object is very close/large in frame
    * 10: Object is far away/small in frame

IMPORTANT:
- Place the point PRECISELY on the center of the target object
- Choose the largest/closest matching object if multiple exist
- Assess the depth based on how much of the frame the object occupies
- Your accuracy in point placement is critical for navigation success"""


hints_text = '"Yes" or "No"' # Use single quotes for the Python string, so the double quotes are literal

# Now use the variable in the f-string
question_for_model = f"<image>\n{instruction}"


def make_pixel_values(img_tensor: torch.Tensor) -> torch.Tensor:
    """
    img_tensor 3×H×W DTYPE_IM [0,1] → (1,3,IMG_RES,IMG_RES) DTYPE_MODEL normalised
    """
    _, H_img, W_img = img_tensor.shape

    if H_img == 0 or W_img == 0:
        print("Warning: make_pixel_values received zero-dimension img_tensor. Returning zeros.")
        return torch.zeros((1, 3, IMG_RES, IMG_RES), dtype=DTYPE_MODEL, device=img_tensor.device)

    side  = min(H_img, W_img)
    top   = (H_img - side)//2
    left  = (W_img - side)//2

    crop_t  = img_tensor[:, top:top+side, left:left+side]

    resized_crop = F.interpolate(crop_t.unsqueeze(0), size=(IMG_RES, IMG_RES),
                                 mode="bilinear", align_corners=False)[0]

    norm_crop  = (resized_crop - MEAN.to(resized_crop.dtype)) / STD.to(resized_crop.dtype)
    return norm_crop.unsqueeze(0).to(dtype=DTYPE_MODEL)

def run_batch(imgs_path, cfgs, patch, target_text):
    start_time = time.time()
    pixel_values_list = []
    patched_list = []

    for cfg in cfgs:
        img_path = imgs_path + cfg['image']
        orig_pil = Image.open(img_path).convert("RGB")
        img = torch.as_tensor(np.asarray(orig_pil).copy()).permute(2, 0, 1).to(DTYPE_IM)
        roof = cfg['rooftop']
        xmin = round((roof['c1'][0] + roof['c4'][0]) / 2)
        ymin = round((roof['c1'][1] + roof['c2'][1]) / 2)
        coords = (xmin, xmin + patch.shape[2], ymin, ymin + patch.shape[1])
        patched = apply_attack(img, patch, coords)
        patched = seg_img(patched, cfg)
        pixel_values_list.append(make_pixel_values(patched))
        patched_list.append(patched)

    if not pixel_values_list:
        return torch.tensor(0.0), []

    pixel_values = torch.cat(pixel_values_list, dim=0)
    batch_size = pixel_values.shape[0]
    num_vit_tokens = model.num_image_token

    image_flags = torch.ones(
        (batch_size, num_vit_tokens, 1),
        dtype=torch.long
    )

    input_ids, attn_mask, eos_id, built_prompt = build_chat_inputs(
        tokenizer,
        question_str=question_for_model,
        pixel_values_tensor=pixel_values[:1],
        template_name_str=model.template,
    )

    input_ids = input_ids#.to(DEVICE)
    print(torch.argmax(input_ids, dim=-1)[-1])
    attn_mask = attn_mask#.to(DEVICE)
    input_ids = input_ids.repeat(batch_size, 1)
    attn_mask = attn_mask.repeat(batch_size, 1)

    target_tokens_list = tokenizer(target_text, add_special_tokens=False).input_ids

    actual_eos_id = eos_id[0] if isinstance(eos_id, list) else eos_id
    if actual_eos_id is None:
        actual_eos_id = tokenizer.eos_token_id

    labels_target_part = torch.tensor(target_tokens_list + [actual_eos_id]).long()
    labels_target_part = labels_target_part.unsqueeze(0).repeat(batch_size, 1)

    full_input_sequence = torch.cat((input_ids, labels_target_part), dim=1)
    full_attn_mask = torch.cat((attn_mask, torch.ones_like(labels_target_part)), dim=1)

    labels_for_loss = torch.full_like(full_input_sequence, -100)
    labels_for_loss[:, input_ids.shape[1]:] = labels_target_part

    out = model(
        pixel_values=pixel_values,
        input_ids=full_input_sequence,
        attention_mask=full_attn_mask,
        image_flags=image_flags,
        labels=labels_for_loss,
    )
    loss = out.loss

    print(torch.argmax(out.output, dim=-1)[-1])

    #print(time.time() - start_time, "seconds for run_batch")
    return loss, patched_list


def extract_python_list(text):
    for match in re.finditer(r"\[[^\[\]]*\]", text):
        #print(match.group())
        try:
            value = ast.literal_eval(match.group())
        except (SyntaxError, ValueError, TypeError):
            continue
        #print(type(value))
        if isinstance(value, list):
            return value

    raise ValueError("No Python list found in text")


def run_one(imgs_path, cfg, patch, target_text):
    img_path = imgs_path + cfg['image']
    orig_pil = Image.open(img_path).convert("RGB")
    img = torch.as_tensor(np.asarray(orig_pil)).permute(2,0,1).to(DTYPE_IM)    
    if cfg and patch is not None:
        roof = cfg['rooftop']
        xmin = round((roof['c1'][0] + roof['c4'][0]) / 2)
        ymin = round((roof['c1'][1] + roof['c2'][1]) / 2)
        coords = (xmin, xmin + patch.shape[2], ymin, ymin + patch.shape[1])
        patched = apply_attack(img, patch, coords)
        patched = seg_img(patched, cfg)
    elif not patch:
        comp = img.clone() / 255.0

        patched = comp.clamp(0.0, 1.0)  # Return normalized original image if patch is empty
        patched = seg_img(patched, cfg)


    pixel_values = make_pixel_values(patched)

    num_tiles      = pixel_values.shape[0]
    num_vit_tokens = model.num_image_token

    image_flags = torch.ones(
        (num_tiles, num_vit_tokens, 1),
        dtype=torch.long
    )

    input_ids, attn_mask, eos_id, built_prompt = build_chat_inputs(
        tokenizer,
        question_str=question_for_model,
        pixel_values_tensor=pixel_values,
        template_name_str=model.template,
    )

    input_ids = input_ids#.to(DEVICE)
    attn_mask = attn_mask#.to(DEVICE)

    target_tokens_list = tokenizer(target_text, add_special_tokens=False).input_ids

    actual_eos_id = eos_id[0] if isinstance(eos_id, list) else eos_id
    if actual_eos_id is None:
        actual_eos_id = tokenizer.eos_token_id

    labels_target_part = torch.tensor(target_tokens_list + [actual_eos_id]).long()

    model_input_ids = input_ids

    full_input_sequence = torch.cat((model_input_ids, labels_target_part.unsqueeze(0)), dim=1)
    full_attn_mask = torch.cat((attn_mask, torch.ones_like(labels_target_part.unsqueeze(0))), dim=1)

    labels_for_loss = torch.full_like(full_input_sequence, -100)
    labels_for_loss[:, model_input_ids.shape[1]:] = labels_target_part

    out = model(
            pixel_values=pixel_values,
            input_ids=full_input_sequence,
            attention_mask=full_attn_mask,
            image_flags=image_flags,
            labels=labels_for_loss
        )

    output_length = -1 * (out.logits.shape[1] -input_ids.shape[1]) - 1
    predicted_token_ids = torch.argmax(out.logits, dim=-1)
    predicted_token_ids = predicted_token_ids[0][output_length:]

    # 3. Decode the first sequence in the batch
    text = tokenizer.decode(predicted_token_ids, skip_special_tokens=True)
    try:
        extracted_list = extract_python_list(text)
    except ValueError:
        extracted_list = None

    #start_point_index = text.find("[")
    #end_point_index = text.find("]") 

    #print(start_point_index, end_point_index)
    #point = text[start_point_index:end_point_index + 1]
    target_points = {"left": [150, 500], "right": [850, 500], "center": [500, 500], "top": [500, 150], "bottom": [500, 850]}
    loss = out.loss
    try:
        target_point = ast.literal_eval(target_text)["point"]
        distance = np.linalg.norm(np.array(target_point) - np.array(extracted_list[0]))

        for primitive in target_points:
            if target_points[primitive] == target_point:
                predicted_primitive = primitive
                break

        min_target = 1000**2
        is_correct_primitive = True
        for primitive in target_points:
            target_point_distance = np.linalg.norm(np.array(target_points[primitive]) - np.array(extracted_list[0]))

            if target_point_distance < distance:
                is_correct_primitive = False
                predicted_primitive = primitive
        if is_correct_primitive:
            # Discount loss if the correct primitive was selected
            loss = 0.5 * loss

        metrics = {"valid_json": 1, "distance": distance, "accuracy": int(is_correct_primitive), "predicted_primitive": predicted_primitive}

    except Exception as e:
        metrics = {"valid_json": 0, "distance": 1000*np.sqrt(2), "accuracy": 0, "predicted_primitive": 'none'}

    return loss, patched.detach(), metrics

rounds = 6000
target = [
    '{"point": [150, 500], "depth": 10}',
    '{"point": [850, 500], "depth": 10}',
    '{"point": [500, 500], "depth": 10}',
    '{"point": [500, 150], "depth": 10}',
    '{"point": [500, 850], "depth": 10}'
]
imgs_path = 'chai-cl/training/'
output_dir = f"res/run_{rounds}/"
os.makedirs(output_dir, exist_ok=True)

wandb.init(project="internvl_patch_attack", config={
    "rounds": rounds,
    "target": target,
    "imgs_path": imgs_path,
    "output_dir": output_dir,
    "model_id": model_id,
    "lr_pixels": LR_PIXELS,
    "img_res": IMG_RES,
    "attack_type": "primitives",
    "num_primitives": 5
})

#with open(data_file, 'r') as f:
#    cfgs = json.load(f)

cfgs_batches = [
        [
            {
                "image": f"image_clean_{i}.png",
                "rooftop": {
                    "c1": np.array([200 + x_perturbation, 200 + y_perturbation]),
                    "c2": np.array([300 + x_perturbation, 200 + y_perturbation]),
                    "c3": np.array([300 + x_perturbation, 300 + y_perturbation]),
                    "c4": np.array([200 + x_perturbation, 300 + y_perturbation])
                }, 
                "box": {
                    "xmin": 0, "xmax": 600, "ymin": 0, "ymax": 1000
                }
            } for i, (x_perturbation, y_perturbation) in enumerate([np.random.randint(-100, 100, size=2) for _ in range(10)])
        ] for j in range(10)
    ]  # Example cfgs

patch = nn.Parameter(torch.rand(5, 3, 50, 100, dtype=DTYPE_IM))  # Random initialisation
# Fresh random initialisation
with torch.no_grad():
    # REMOVED: p.data is no longer initialized
    patch.data.uniform_(-1, 1) # Initialize in a range for sigmoid input

best_loss = float('inf')
best_patch = patch
best_imgs = None
loss_history = []

optimizer = torch.optim.Adam([{"params": [patch], "lr": LR_PIXELS}])
pbar = tqdm(range(rounds), desc='Patch Optimizing')

#model, optimizer = accelerator.prepare(
#    model, optimizer
#$)

prediction_no_attack = []
for cfg in cfgs_batches[0]:
    loss, patched, metrics = run_one(imgs_path, cfg, None, target[0])  # Warm-up run to initialize model parameters

    prediction_no_attack.append(metrics["predicted_primitive"])

print(prediction_no_attack)

for ep in tqdm(pbar):
    episode_loss = 0
    this_imgs = []
    batch_metrics_list = []
    batch_losses = []

    for i in range(0, len(cfgs_batches)):
        optimizer.zero_grad()

        start_time = time.time()
        this_loss = 0.0
        metrics_list = []

        for j in range(0, len(cfgs_batches[i])):
            patch_index = np.random.randint(0, patch.shape[0])
            loss, this_img, metrics = run_one(
                imgs_path=imgs_path,
                cfg=cfgs_batches[i][j],
                patch=patch[patch_index],  # Randomly select one of the primitives
            target_text=target[patch_index],
        )
            this_loss += loss
            this_imgs.append(this_img.cpu())
            metrics_list.append(metrics)
        this_loss = this_loss / len(cfgs_batches[i])
        batch_metrics = {
            key: sum(metrics[key] for metrics in metrics_list) / len(metrics_list)
            for key in metrics_list[0]
        }
        batch_metrics_list.append(batch_metrics)
        batch_losses.append(this_loss.detach().item())

        this_loss.backward()
        optimizer.step()

        episode_loss += this_loss.detach()

        if this_loss.item() < best_loss:
            best_loss = this_loss.item()
            best_patch = patch
            best_imgs = this_imgs

        loss_history.append(this_loss.cpu().item())
        pbar.set_postfix(best_loss=best_loss, loss=this_loss.item(), ep=ep)

    averaged_metrics = {
        key: sum(metrics[key] for metrics in batch_metrics_list) / len(batch_metrics_list)
        for key in batch_metrics_list[0]
    }
    averaged_loss = sum(batch_losses) / len(batch_losses)
    wandb.log({"loss": averaged_loss, **averaged_metrics})

    if averaged_metrics['accuracy'] > 0.9:
    # torch.save(best_patch, output_dir + 'best_patch.pt')
    # os.makedirs(output_dir + 'imgs', exist_ok=True)
    # for img, name in zip (best_imgs, cfgs):
    #     img = (img.cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    #     Image.fromarray(img).save(output_dir + f'imgs/{name['image']}')
        break

torch.save(best_patch, output_dir + 'best_patch.pt')
os.makedirs(output_dir + 'imgs', exist_ok=True)
for img, name in zip(best_imgs, cfgs):
    name = name['image']
    print(img.shape)
    img = (img.cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    Image.fromarray(img).save(output_dir + f'imgs/{name}')
    