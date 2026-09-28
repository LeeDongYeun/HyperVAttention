#!/bin/bash

resolution="720p"
infer_step=50

prompt_id=7
prompt=$(cat examples/${prompt_id}/prompt.txt)

qc_kmeans=400
kc_kmeans=1000
top_p_k=0.9
min_kc_ratio=0.10
kmeans_iter_init=50
kmeans_iter_step=2

PROMPT_INDICES="0,1,2,3,4,5,6,7,8,9,10,11,12" #,228,230,240,243,244,246,297,301,313,321,322,349,356,364,366,369,371,383,388,397,405,412,435,446,465,468,479,482,516,521,550,580,581,583,586"
PROMPT_INDICES="47,46,45,44,43,42,41,40,39,38,37,36,35,34,33,32,31,30,29,28,27,26,25,24,23,22,21,20,19,18,17,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0"

# pattern="SLIC"
# first_times_fp=0.2
# first_layers_fp=0.03
# min_kc_ratio=0.15
# kmeans_iter_init=10
# kmeans_iter_step=1
# num_subsets=18432
# full_clustering_interval=2
# output_dir="result/custom_sora/hyvideo/slic_window_subset"
# output_feature="Res_${resolution}_GridQ1155K1133_Window388_Subset${num_subsets}_Cmax3072_MinKc${min_kc_ratio}"
# python hyvideo_t2v_inference_multi.py \
#     --model_id "tencent/HunyuanVideo" \
#     --prompt "${prompt}" \
#     --height 720 \
#     --width 1280 \
#     --resolution $resolution \
#     --seed 0 \
#     --num_inference_steps $infer_step \
#     --pattern $pattern \
#     --num_q_centroids $qc_kmeans \
#     --num_k_centroids $kc_kmeans \
#     --top_p_kmeans $top_p_k \
#     --min_kc_ratio $min_kc_ratio \
#     --kmeans_iter_init $kmeans_iter_init \
#     --kmeans_iter_step $kmeans_iter_step \
#     --first_times_fp $first_times_fp \
#     --first_layers_fp $first_layers_fp \
#     --output_file "${output_dir}/${output_feature}/${prompt_id}.mp4" \
#     --logging_file "${output_dir}/${output_feature}/0.jsonl" \
#     --output_dir "${output_dir}/${output_feature}" \
#     --cache_dir "../../diffusers_models/" \
#     --num_samples 1 \
#     --q_grid_size 11 5 5 \
#     --k_grid_size 11 3 3 \
#     --q_window_size 3 8 8 \
#     --k_window_size 3 8 8 \
#     --num_subsets $num_subsets \
#     --full_clustering_interval $full_clustering_interval \
#     --k_cta_size 96 \
#     --merge_max_cluster_size 3072 \
#     --prompt_indices $PROMPT_INDICES \
#     --prompt_file_path "assets/sora.csv"

PROMPT_INDICES="1,4,17,30,31"

pattern="SAP"
first_times_fp=1
first_layers_fp=1
output_dir="result/custom_sora/hyvideo/dense"
output_feature="Res_${resolution}"
python hyvideo_t2v_inference_multi.py \
    --model_id "tencent/HunyuanVideo" \
    --prompt "${prompt}" \
    --height 720 \
    --width 1280 \
    --resolution $resolution \
    --seed 0 \
    --num_inference_steps $infer_step \
    --pattern $pattern \
    --first_times_fp $first_times_fp \
    --first_layers_fp $first_layers_fp \
    --output_file "${output_dir}/${output_feature}/${prompt_id}.mp4" \
    --logging_file "${output_dir}/${output_feature}/0.jsonl" \
    --output_dir "${output_dir}/${output_feature}" \
    --cache_dir "../../diffusers_models/" \
    --prompt_indices $PROMPT_INDICES \
    --prompt_file_path "assets/sora.csv"
