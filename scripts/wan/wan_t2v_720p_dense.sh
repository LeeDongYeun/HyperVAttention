#!/bin/bash

prompt_id=1
prompt=$(cat examples/${prompt_id}/prompt.txt)

infer_step=50
resolution="720p"
height=720
width=1280

pattern="dense"
output_dir="result/wan_t2v/dense"
output_feature="Res_${resolution}"
python wan_t2v_inference.py \
    --seed 0 \
    --model_id "Wan-AI/Wan2.2-T2V-A14B-Diffusers" \
    --prompt "${prompt}" \
    --num_inference_steps $infer_step \
    --height $height \
    --width $width \
    --output_dir "${output_dir}/${output_feature}" \
    --cache_dir "../diffusers_models/" \
    --pattern $pattern