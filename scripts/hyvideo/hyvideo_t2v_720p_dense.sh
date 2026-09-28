#!/bin/bash

prompt_id=7
prompt=$(cat examples/${prompt_id}/prompt.txt)

infer_step=50
resolution="720p"
height=720
width=1280

pattern="dense"
output_dir="result/temp/hyvideo_t2v_dense"
output_feature="Res_${resolution}"

python hyvideo_t2v_inference.py \
    --seed 0 \
    --model_id "tencent/HunyuanVideo" \
    --prompt "${prompt}" \
    --num_inference_steps $infer_step \
    --height $height \
    --width $width \
    --output_dir "${output_dir}/${output_feature}" \
    --cache_dir "../diffusers_models/" \
    --pattern $pattern
