#!/bin/bash

prompt_id=1
prompt=$(cat examples/${prompt_id}/prompt.txt)
image_path="examples/${prompt_id}/image.jpg"

infer_step=50
resolution="720p"

pattern="HVA"
first_times_fp=0.2
first_layers_fp=0.03
top_p=0.9
min_kc_ratio=0.18
clustering_iter_init=10
clustering_iter_step=1
q_grid_size=(7 6 6)
k_grid_size=(6 4 4)
q_window_size=(3 8 8)
k_window_size=(3 8 8)
num_subsets=12288
full_clustering_interval=2
q_cta_size=128
k_cta_size=96
merge_max_cluster_size=2048

output_dir="result/wan_i2v/hva"
grid_tag="Q${q_grid_size[0]}${q_grid_size[1]}${q_grid_size[2]}K${k_grid_size[0]}${k_grid_size[1]}${k_grid_size[2]}"
output_feature="Res_${resolution}_Grid${grid_tag}_Subset${num_subsets}"
python wan_i2v_inference.py \
    --seed 0 \
    --model_id "Wan-AI/Wan2.2-I2V-A14B-Diffusers" \
    --prompt "${prompt}" \
    --image_path "${image_path}" \
    --num_inference_steps $infer_step \
    --resolution $resolution \
    --output_dir "${output_dir}/${output_feature}" \
    --cache_dir "../diffusers_models/" \
    --pattern $pattern \
    --first_times_fp $first_times_fp \
    --first_layers_fp $first_layers_fp \
    --top_p $top_p \
    --min_kc_ratio $min_kc_ratio \
    --clustering_iter_init $clustering_iter_init \
    --clustering_iter_step $clustering_iter_step \
    --q_grid_size "${q_grid_size[@]}" \
    --k_grid_size "${k_grid_size[@]}" \
    --q_window_size "${q_window_size[@]}" \
    --k_window_size "${k_window_size[@]}" \
    --num_subsets $num_subsets \
    --full_clustering_interval $full_clustering_interval \
    --q_cta_size $q_cta_size \
    --k_cta_size $k_cta_size \
    --merge_max_cluster_size $merge_max_cluster_size
