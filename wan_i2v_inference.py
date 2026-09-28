import argparse
import json
import os
import sys
import gc
import math
from copy import deepcopy

import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
from diffusers.utils import export_to_video, load_image
from termcolor import colored

from dataloader import get_prompts_from_csv
from hva.models.wan.inference import replace_wan_attention
from hva.timer import print_operator_log_data
from hva.utils.seed import seed_everything
from hva.logger import logger, TqdmLogger


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate video from text prompt using Wan-Diffuser")
    parser.add_argument("--model_id", type=str, default="Wan-AI/Wan2.2-I2V-A14B-Diffusers", help="Model ID to use for generation")
    parser.add_argument("--prompt", type=str, default=None, help="Text prompt for video generation")
    parser.add_argument("--image_path", type=str, default=None, help="Path of image")
    parser.add_argument("--prompt_file_path", type=str, default="assets/PenguinVideoBenchmark.csv", help="Path to the CSV file containing prompts.")
    parser.add_argument("--image_prompt_dir", type=str, default='../data/vbench/center_crop_1280x720/', help="Directory containing images named by index (e.g., 000.png)")
    parser.add_argument("--prompt_indices", type=str, default=None,help="Comma-separated list of CSV row indices (e.g. '0,6,12,35'). If provided, indices are selected instead of random sampling.")
    parser.add_argument("--negative_prompt", type=str, default=None, help="Negative text prompt to avoid certain features")

    parser.add_argument("--num_samples", type=int, default=700, help="Number of random prompts to sample from the CSV file for execution")
    parser.add_argument("--output_dir", type=str, default="./output", help="Output save directory for generated videos")
    parser.add_argument("--cache_dir", type=str, default='../diffusers_models/', help="Diffusers model cache directory")

    parser.add_argument("--num_frames", type=int, default=81, help="Number of frames in the generated video")
    parser.add_argument("--num_inference_steps", type=int, default=50, help="Number of denoising steps in the generated video")
    parser.add_argument("--resolution", type=str, default="720p", choices=["480p", "720p"], help="Resolution of the generated video")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for generation")

    parser.add_argument("--pattern", type=str, default="dense", choices=["dense", "HVA"])
    parser.add_argument("--first_layers_fp", type=float, default=0.3, help="The percentage of timesteps to leave in FP")
    parser.add_argument("--first_times_fp", type=float, default=0.03, help="The percentage of layers to leave in FP")
    parser.add_argument("--last_times_fp", type=float, default=0.0, help="Only works for best config. Leave the Last 0% timestep in FP")
    
    parser.add_argument("--top_p", type=float, default=0.9, help="Top-p threshold for block selection.")
    parser.add_argument("--min_kc_ratio", type=float, default=0, help="At least this proportion of key blocks to keep per query block.")
    parser.add_argument("--clustering_iter_init", type=int, default=0, help="Number of clustering iterations for initialization.")
    parser.add_argument("--clustering_iter_step", type=int, default=0, help="Number of clustering iterations for other diffusion steps.")
    parser.add_argument("--zero_step_clustering_init", action="store_true", help="Initialize the centroids for the first step in HVA, not after warmup.")

    parser.add_argument('--q_grid_size', type=int, nargs=3, default=[7, 6, 6], help='Grid size (T, H, W) for 3D Local window clustering.')
    parser.add_argument('--k_grid_size', type=int, nargs=3, default=[6, 4, 4], help='Grid size (T, H, W) for 3D Local window clustering.')
    parser.add_argument('--q_window_size', type=int, nargs=3, default=[3, 8, 8], help='Window size (T, H, W) for 3D Local window clustering.')
    parser.add_argument('--k_window_size', type=int, nargs=3, default=[3, 8, 8], help='Window size (T, H, W) for 3D Local window clustering.')
    parser.add_argument('--num_subsets', type=int, default=12288, help='Number of subsets for clustering.')
    parser.add_argument('--full_clustering_interval', type=int, default=2, help='Interval for full clustering.')
    parser.add_argument('--q_cta_size', type=int, default=128, help='Query tile size.')
    parser.add_argument('--k_cta_size', type=int, default=96, help='Key tile size.')
    parser.add_argument('--merge_margin', type=int, default=0, help='Mask merging margin')
    parser.add_argument('--merge_max_cluster_size', type=int, default=2048, help='Maximum cluster size for cluster merging.')

    args = parser.parse_args()

    # Save Configuration
    os.makedirs(args.output_dir, exist_ok=True)
    config_path = os.path.join(args.output_dir, "config.txt")
    with open(config_path, "w", encoding="utf-8") as f:
        f.write("=== Configuration ===\n")
        json.dump(vars(args), f, indent=4, ensure_ascii=False)
        f.write("\n======================")

    logger.add(os.path.join(args.output_dir, "execution.log"), format="{message}")
    seed_everything(args.seed)

    # In some cases it will raise RuntimeError: cusolver error: CUSOLVER_STATUS_INTERNAL_ERROR
    torch.backends.cuda.preferred_linalg_library(backend="magma")
    
    #########################################################
    # Load the model
    #########################################################
    flow_shift = 5.0  # 5.0 for 720P, 3.0 for 480P
    scheduler = UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, num_train_timesteps=1000, flow_shift=flow_shift)
    pipe = WanImageToVideoPipeline.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, cache_dir=args.cache_dir)
    pipe.scheduler = scheduler
    pipe.to("cuda")
    
    config = pipe.transformer.config
    
    #########################################################
    # Translate the percentage of warmup of layers and timesteps to the actual layers and timesteps
    #########################################################
    ref_scheduler = deepcopy(pipe.scheduler)
    ref_scheduler.set_timesteps(args.num_inference_steps)
    ref_timesteps = ref_scheduler.timesteps
    
    num_fp_timesteps = math.floor(args.first_times_fp * args.num_inference_steps)
    num_fp_layers = math.floor(args.first_layers_fp * config.num_layers)
    if num_fp_timesteps > 0:
        args.first_times_fp = ref_scheduler.timesteps[num_fp_timesteps - 1] - 1
    else:
        args.first_times_fp = 1001 # 1000 is the first timestep
        
    num_last_fp_timesteps = math.floor(args.last_times_fp * args.num_inference_steps)
    if num_last_fp_timesteps > 0:
        args.last_times_fp = ref_timesteps[-num_last_fp_timesteps] + 1
    else:
        args.last_times_fp = -1 # -1 means no last timesteps in FP

    args.first_layers_fp = num_fp_layers
    
    logger.info(f"Warmup of Timesteps: {num_fp_timesteps} / {args.num_inference_steps} || {args.first_times_fp} / 1000 use FP")
    logger.info(f"Last Timesteps in FP: {num_last_fp_timesteps} / {args.num_inference_steps} || {args.last_times_fp} / 1000 use FP")
    logger.info(f"Warmup of Layers: {num_fp_layers} / {config.num_layers} use FP")

    #########################################################
    # Load the prompt and image path
    #########################################################
    if args.negative_prompt is None:
        args.negative_prompt = "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"

    default_prompt = "A cat walks on the grass, realistic"
    # Parse optional CSV indices once so the execution path stays simple below.
    try:
        prompt_indices = (
            [int(x.strip()) for x in args.prompt_indices.split(",") if x.strip()]
            if args.prompt_indices is not None
            else None
        )
    except ValueError:
        print(colored(f"Error: --prompt_indices must be comma-separated integers. Got: '{args.prompt_indices}'", "red"))
        exit(1)

    # prompt_indices takes priority; otherwise run a single prompt with --image_path.
    if prompt_indices is None:
        # Fall back to a single prompt run when no CSV indices are given.
        if args.prompt is None:
            print(colored("No prompt_indices or prompt provided. Falling back to the default prompt and --image_path.", "green"))
        else:
            print(colored("No prompt_indices provided. Using the direct prompt input with --image_path.", "green"))
        args.prompt = args.prompt or default_prompt
        prompts_to_run = [{"prompt": args.prompt, "index": "000", "image_path": args.image_path}]
        prompt_summary = args.prompt
    else:
        # Build a multi-run prompt list from the requested CSV rows.
        print(colored("prompt_indices provided. Falling back to CSV prompt indices.", "green"))
        prompts_to_run = get_prompts_from_csv(args.prompt_file_path, args.num_samples, indices=prompt_indices)
        if not prompts_to_run:
            print(colored("No prompts were sampled. Exiting.", "red"))
            exit()
        prompt_summary = f"Prompt indices: {prompt_indices}"

    print("=" * 20 + " Prompts " + "=" * 20)
    print(f"{prompt_summary}\n\nNegative Prompt: {args.negative_prompt}")

    #########################################################
    # Generate the video
    #########################################################
    for i, run_data in enumerate(prompts_to_run):
        current_seed = args.seed
        seed_everything(current_seed)
        generator = torch.Generator(device="cuda").manual_seed(current_seed)
        generator = torch.manual_seed(current_seed)

        current_prompt = run_data["prompt"]
        current_index = run_data["index"]
        current_image_path = run_data.get("image_path", args.image_path)

        if "image_path" not in run_data and args.image_prompt_dir is not None:
            current_image_path = os.path.join(args.image_prompt_dir, f"{str(current_index).zfill(3)}.png")

        if current_prompt is None:
            logger.info("Skipping empty prompt")
            continue

        assert current_image_path is not None, "Image path must be provided"
        image = load_image(current_image_path)

        # Reshape Image
        max_area = 720 * 1280 if args.resolution == "720p" else 480 * 832
        aspect_ratio = image.height / image.width
        mod_value = pipe.vae_scale_factor_spatial * pipe.transformer.config.patch_size[1]
        height = round(np.sqrt(max_area * aspect_ratio)) // mod_value * mod_value
        width = round(np.sqrt(max_area / aspect_ratio)) // mod_value * mod_value
        image = image.resize((width, height))

        logging_file = os.path.join(args.output_dir, f"{current_index}.jsonl")
        output_file_name = os.path.join(args.output_dir, f"{current_index}.mp4")

        if os.path.exists(output_file_name):
            logger.info(f"Output file {output_file_name} already exists. Skipping generation.")
            continue
            
        print("\n" + "=" * 20 + f" Run {i+1}/{len(prompts_to_run)} - Index: {current_index} " + "=" * 20)
        print(f"Prompt: {current_prompt}")
        logger.info(f"\n✅ Generating ID: {output_file_name}")

        #########################################################
        # Replace the attention & time logger
        #########################################################
        if args.pattern == "HVA":
            replace_wan_attention(
                pipe,
                height,
                width,
                args.num_frames,
                first_layers_fp=args.first_layers_fp,
                first_times_fp=args.first_times_fp,
                last_times_fp=args.last_times_fp,
                pattern=args.pattern,
                top_p=args.top_p,
                min_kc_ratio=args.min_kc_ratio,
                logging_file=logging_file,
                clustering_iter_init=args.clustering_iter_init,
                clustering_iter_step=args.clustering_iter_step,
                zero_step_clustering_init=args.zero_step_clustering_init,
                q_grid_size=tuple(args.q_grid_size),
                k_grid_size=tuple(args.k_grid_size),
                q_window_size=tuple(args.q_window_size),
                k_window_size=tuple(args.k_window_size),
                num_subsets=args.num_subsets,
                full_clustering_interval=args.full_clustering_interval,
                q_cta_size=args.q_cta_size,
                k_cta_size=args.k_cta_size,
                merge_margin=args.merge_margin,
                merge_max_cluster_size=args.merge_max_cluster_size,
            )

        # Print time logger
        hooks = []
        for block in pipe.transformer.blocks:
            hooks.append(block.register_forward_hook(print_operator_log_data))
            
        original_stderr = sys.stderr
        tqdm_logger = TqdmLogger(original_stderr)
        sys.stderr = tqdm_logger
        try:
            output = pipe(
                image=image,
                prompt=current_prompt,
                negative_prompt=args.negative_prompt,
                height=height,
                width=width,
                num_frames=args.num_frames,
                guidance_scale=5.0,
                num_inference_steps=args.num_inference_steps,
                generator=generator,
            ).frames[0]
        finally:
            tqdm_logger.save_final_log()
            sys.stderr = original_stderr
            # Remove hooks to avoid leaking hooks or double logging across loops
            for hook in hooks:
                hook.remove()

        export_to_video(output, output_file_name, fps=16)
        print(colored(f"Successfully generated video for Index {current_index} to {output_file_name}", "green"))

        del output

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
