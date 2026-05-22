import os
import sys
import time

# Force UTF-8 output on Windows (avoids cp1252 UnicodeEncodeError)
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import torch
from compel import Compel, ReturnedEmbeddingsType
from diffusers import StableDiffusionXLImg2ImgPipeline
from PIL import Image
from tqdm import tqdm

# ── Hardcoded paths ───────────────────────────────────────────────────────────
INPUT_IMAGE_PATH  = "input/input.jpeg"
OUTPUT_IMAGE_PATH = "output/result.jpg"

# ── Generation settings ───────────────────────────────────────────────────────
PROMPT = (
    "undress the outfit into sexy bikini while keeping body proportions natural."
)
NEGATIVE_PROMPT = "blurry, low quality, distorted, ugly, watermark, noise, deformed hands, bad anatomy"
STRENGTH        = 0.6   # 0.3 = subtle edit  |  0.9 = heavy transformation
GUIDANCE_SCALE  = 7.5
NUM_STEPS       = 30
TARGET_SIZE     = (1024, 1024)
MODEL_ID        = "stabilityai/stable-diffusion-xl-base-1.0"


def print_banner():
    print()
    print("=" * 62)
    print("  SDXL img2img — Text-Guided Image Transformation")
    print("=" * 62)


def print_device_info():
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  GPU  : {name} ({vram:.1f} GB VRAM)")
        print(f"  Mode : fp16 + CPU offload  (optimized for 4 GB)")
    else:
        print("  GPU  : Not detected — running on CPU (expect 15–30 min/image)")
    print()


def load_pipeline():
    print("[1/3] Loading SDXL model ...")
    print("      First run downloads ~6.5 GB — please wait\n")

    t0 = time.time()

    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    )
    # Optimizations applied AFTER embedding building — see main()

    print(f"\n      Model ready  ({time.time() - t0:.1f}s)")
    return pipe


def load_image():
    print(f"\n[2/3] Loading input image ...")
    print(f"      Path : {INPUT_IMAGE_PATH}")

    if not os.path.exists(INPUT_IMAGE_PATH):
        print(f"\n  ERROR: file not found — '{INPUT_IMAGE_PATH}'")
        print("  Place a .jpg or .png image at that path, then rerun.")
        sys.exit(1)

    img = Image.open(INPUT_IMAGE_PATH).convert("RGB")
    original = img.size
    img = img.resize(TARGET_SIZE, Image.LANCZOS)

    print(f"      Original : {original[0]}x{original[1]}")
    print(f"      Resized  : {TARGET_SIZE[0]}x{TARGET_SIZE[1]}")
    return img


def build_embeddings(pipe):
    # Compel chunks the prompt into 77-token segments and concatenates embeddings,
    # bypassing CLIP's hard 77-token truncation limit
    compel = Compel(
        tokenizer=[pipe.tokenizer, pipe.tokenizer_2],
        text_encoder=[pipe.text_encoder, pipe.text_encoder_2],
        returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
        requires_pooled=[False, True],
        truncate_long_prompts=False,
    )
    conditioning, pooled             = compel(PROMPT)
    neg_conditioning, neg_pooled     = compel(NEGATIVE_PROMPT)
    [conditioning, neg_conditioning] = compel.pad_conditioning_tensors_to_same_length(
        [conditioning, neg_conditioning]
    )
    return conditioning, pooled, neg_conditioning, neg_pooled


def generate(pipe, image, conditioning, pooled, neg_conditioning, neg_pooled):
    # With strength < 1.0 the scheduler skips early timesteps,
    # so actual denoising steps = int(NUM_STEPS * STRENGTH)
    actual_steps = max(1, int(NUM_STEPS * STRENGTH))

    print(f"\n[3/3] Generating ...")
    print(f"      Prompt        : {PROMPT[:58]}{'...' if len(PROMPT) > 58 else ''}")
    print(f"      Strength      : {STRENGTH}  ->  {actual_steps} active steps of {NUM_STEPS}")
    print(f"      Guidance scale: {GUIDANCE_SCALE}")
    print()

    pbar = tqdm(
        total=actual_steps,
        desc="  Denoising",
        unit="step",
        ncols=62,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
    )

    def on_step_end(pipe, step, timestep, callback_kwargs):
        pbar.update(1)
        return callback_kwargs

    t0 = time.time()

    try:
        result = pipe(
            prompt_embeds=conditioning,
            pooled_prompt_embeds=pooled,
            negative_prompt_embeds=neg_conditioning,
            negative_pooled_prompt_embeds=neg_pooled,
            image=image,
            strength=STRENGTH,
            guidance_scale=GUIDANCE_SCALE,
            num_inference_steps=NUM_STEPS,
            callback_on_step_end=on_step_end,
            callback_on_step_end_tensor_inputs=["latents"],
        ).images[0]
    except torch.cuda.OutOfMemoryError:
        pbar.close()
        print("\n  ERROR: GPU ran out of memory.")
        print("  Change pipe.enable_model_cpu_offload()")
        print("  to    pipe.enable_sequential_cpu_offload()  and rerun.")
        sys.exit(1)

    pbar.close()
    return result, time.time() - t0


def save_output(image):
    os.makedirs(os.path.dirname(OUTPUT_IMAGE_PATH), exist_ok=True)
    image.save(OUTPUT_IMAGE_PATH)


def main():
    print_banner()
    print_device_info()

    pipe  = load_pipeline()
    image = load_image()

    # Build embeddings while model is still on CPU (before offload hooks are set)
    print("\n      Building long-prompt embeddings (compel) ...")
    conditioning, pooled, neg_conditioning, neg_pooled = build_embeddings(pipe)
    print("      Embeddings ready")

    # Apply 4GB VRAM optimizations after embedding building
    pipe.enable_model_cpu_offload()
    pipe.enable_attention_slicing()

    result, elapsed = generate(pipe, image, conditioning, pooled, neg_conditioning, neg_pooled)
    save_output(result)

    print()
    print("=" * 62)
    print(f"  Done in {elapsed:.1f}s")
    print(f"  Output : {OUTPUT_IMAGE_PATH}")
    print("=" * 62)
    print()


if __name__ == "__main__":
    main()
