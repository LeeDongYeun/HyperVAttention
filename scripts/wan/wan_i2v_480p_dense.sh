#!/bin/bash

prompt_id=1
prompt=$(cat examples/${prompt_id}/prompt.txt)
image_path="examples/${prompt_id}/image.jpg"

infer_step=50
resolution="480p"

pattern="dense"
output_dir="result/wan_i2v/dense"
output_feature="Res_${resolution}"
python wan_i2v_inference.py \
    --seed 0 \
    --model_id "Wan-AI/Wan2.2-I2V-A14B-Diffusers" \
    --prompt "${prompt}" \
    --image_path "${image_path}" \
    --num_inference_steps $infer_step \
    --resolution $resolution \
    --output_dir "${output_dir}/${output_feature}" \
    --cache_dir "../diffusers_models/" \
    --pattern $pattern