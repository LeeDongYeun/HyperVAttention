#!/bin/bash

# export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/ubuntu/.local/lib/python3.10/site-packages/libcuvs/lib64/
# export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/lib/python3.10/dist-packages/libcuvs/lib64/
# export CUDA_LAUNCH_BLOCKING=1
# export TORCH_USE_CUDA_DSA=1

resolution="720p"
infer_step=50

prompt_id=1

prompt=$(cat examples/${prompt_id}/prompt.txt)
image_path="examples/${prompt_id}/image.jpg"

first_times_fp=0.2
first_layers_fp=0.03

# KMEANS_BLOCK Attention Example
# Define K-means specific parameters
qc_kmeans=300
kc_kmeans=1000
top_p_k=0.9
min_kc_ratio=0.10
kmeans_iter_init=50
kmeans_iter_step=2

PROMPT_INDICES="20,23,26,29,31,32,33,49,58,72,73,78,80,85,91" #,103,107,113,120,123,132,142,154,155,159,167,168,171,178,182,195,198,205,210,216,227,232,260,263,267,271,280,284,288,294,296,299,310,318,354"
PROMPT_INDICES="20,23,26,29,31,32,33,49,58,72,73,78,80,85,91,103,107,113,120,123,132,142,154,155,159,167,168,171,178,182,195,198,205,210,216,227,232,260,263,267,271,280,284,288,294,296,299,310,318,354"

pattern="SAP"
first_times_fp=1
first_layers_fp=1
output_dir="result/dense"
output_feature="Res_${resolution}"
python wan_i2v_inference_multi.py \
    --model_id "Wan-AI/Wan2.2-I2V-A14B-Diffusers" \
    --prompt "${prompt}" \
    --seed 0 \
    --num_inference_steps $infer_step \
    --pattern $pattern \
    --first_times_fp $first_times_fp \
    --first_layers_fp $first_layers_fp \
    --output_file "${output_dir}/${output_feature}/${prompt_id}.mp4" \
    --logging_file "${output_dir}/${output_feature}/0.jsonl" \
    --output_dir "${output_dir}/${output_feature}" \
    --cache_dir "../diffusers_models/" \
    --prompt_indices $PROMPT_INDICES

pattern="SAP"
first_times_fp=0.2
first_layers_fp=0.03
min_kc_ratio=0.1
kmeans_iter_init=50
kmeans_iter_step=2
output_dir="result/svg2"
output_feature="Res_${resolution}"
python wan_i2v_inference_multi.py \
    --model_id "Wan-AI/Wan2.2-I2V-A14B-Diffusers" \
    --prompt "${prompt}" \
    --seed 0 \
    --num_inference_steps $infer_step \
    --pattern $pattern \
    --num_q_centroids $qc_kmeans \
    --num_k_centroids $kc_kmeans \
    --top_p_kmeans $top_p_k \
    --min_kc_ratio $min_kc_ratio \
    --kmeans_iter_init $kmeans_iter_init \
    --kmeans_iter_step $kmeans_iter_step \
    --first_times_fp $first_times_fp \
    --first_layers_fp $first_layers_fp \
    --output_file "${output_dir}/${output_feature}/${prompt_id}.mp4" \
    --logging_file "${output_dir}/${output_feature}/0.jsonl" \
    --output_dir "${output_dir}/${output_feature}" \
    --image_prompt_dir "../data/vbench/center_crop_1280x720/" \
    --cache_dir "../diffusers_models/" \
    --prompt_indices $PROMPT_INDICES


pattern="SLIC"
first_times_fp=0.2
first_layers_fp=0.03
min_kc_ratio=0.12
kmeans_iter_init=10
kmeans_iter_step=1
num_subsets=12288
full_clustering_interval=2
output_dir="result/slic_window_subset"
output_feature="Res_${resolution}_GridQ766K644_Window367_Subset${num_subsets}_MinKc${min_kc_ratio}"
python wan_i2v_inference_multi.py \
    --model_id "Wan-AI/Wan2.2-I2V-A14B-Diffusers" \
    --prompt "${prompt}" \
    --seed 0 \
    --num_inference_steps $infer_step \
    --pattern $pattern \
    --num_q_centroids $qc_kmeans \
    --num_k_centroids $kc_kmeans \
    --top_p_kmeans $top_p_k \
    --min_kc_ratio $min_kc_ratio \
    --kmeans_iter_init $kmeans_iter_init \
    --kmeans_iter_step $kmeans_iter_step \
    --first_times_fp $first_times_fp \
    --first_layers_fp $first_layers_fp \
    --output_file "${output_dir}/${output_feature}/${prompt_id}.mp4" \
    --logging_file "${output_dir}/${output_feature}/0.jsonl" \
    --output_dir "${output_dir}/${output_feature}" \
    --cache_dir "../diffusers_models/" \
    --q_grid_size 7 6 6 \
    --k_grid_size 6 4 4 \
    --q_window_size 3 8 8 \
    --k_window_size 3 8 8 \
    --num_subsets $num_subsets \
    --full_clustering_interval $full_clustering_interval \
    --k_cta_size 96 \
    --merge_max_cluster_size 2048 \
    --prompt_indices $PROMPT_INDICES

pattern="SLIC"
first_times_fp=0.2
first_layers_fp=0.03
min_kc_ratio=0.18
kmeans_iter_init=10
kmeans_iter_step=1
num_subsets=12288
full_clustering_interval=2
output_dir="result/slic_window_subset"
output_feature="Res_${resolution}_GridQ766K644_Window367_Subset${num_subsets}_MinKc${min_kc_ratio}"
python wan_i2v_inference_multi.py \
    --model_id "Wan-AI/Wan2.2-I2V-A14B-Diffusers" \
    --prompt "${prompt}" \
    --seed 0 \
    --num_inference_steps $infer_step \
    --pattern $pattern \
    --num_q_centroids $qc_kmeans \
    --num_k_centroids $kc_kmeans \
    --top_p_kmeans $top_p_k \
    --min_kc_ratio $min_kc_ratio \
    --kmeans_iter_init $kmeans_iter_init \
    --kmeans_iter_step $kmeans_iter_step \
    --first_times_fp $first_times_fp \
    --first_layers_fp $first_layers_fp \
    --output_file "${output_dir}/${output_feature}/${prompt_id}.mp4" \
    --logging_file "${output_dir}/${output_feature}/0.jsonl" \
    --output_dir "${output_dir}/${output_feature}" \
    --cache_dir "../diffusers_models/" \
    --q_grid_size 7 6 6 \
    --k_grid_size 6 4 4 \
    --q_window_size 3 8 8 \
    --k_window_size 3 8 8 \
    --num_subsets $num_subsets \
    --full_clustering_interval $full_clustering_interval \
    --k_cta_size 96 \
    --merge_max_cluster_size 2048 \
    --prompt_indices $PROMPT_INDICES

pattern="SVG"
min_kc_ratio=0.1
first_times_fp=0.2
first_layers_fp=0.03
kmeans_iter_init=50
kmeans_iter_step=2
output_dir="result/svg"
output_feature="Res_${resolution}"
python wan_i2v_inference_multi.py \
    --model_id "Wan-AI/Wan2.2-I2V-A14B-Diffusers" \
    --prompt "${prompt}" \
    --seed 0 \
    --num_inference_steps $infer_step \
    --pattern $pattern \
    --first_times_fp $first_times_fp \
    --first_layers_fp $first_layers_fp \
    --output_file "${output_dir}/${output_feature}/${prompt_id}.mp4" \
    --logging_file "${output_dir}/${output_feature}/0.jsonl" \
    --output_dir "${output_dir}/${output_feature}" \
    --image_prompt_dir "../data/vbench/center_crop_1280x720/" \
    --cache_dir "../diffusers_models/" \
    --sparsity 0.3 \
    --num_sampled_rows 64 \
    --prompt_indices $PROMPT_INDICES

first_times_fp=0.2
first_layers_fp=0.03
q_cta_size=128
k_cta_size=64
sparsity=0.3
pattern="SPARGE"
output_dir="result/sparge"
output_feature="Res_${resolution}_Q${q_cta_size}K${k_cta_size}_S${sparsity}"
python wan_i2v_inference_multi.py \
    --model_id "Wan-AI/Wan2.2-I2V-A14B-Diffusers" \
    --prompt "${prompt}" \
    --seed 0 \
    --num_inference_steps $infer_step \
    --pattern $pattern \
    --first_times_fp $first_times_fp \
    --first_layers_fp $first_layers_fp \
    --output_file "${output_dir}/${output_feature}/${prompt_id}.mp4" \
    --logging_file "${output_dir}/${output_feature}/0.jsonl" \
    --output_dir "${output_dir}/${output_feature}" \
    --image_prompt_dir "../data/vbench/center_crop_1280x720/" \
    --cache_dir "../diffusers_models/" \
    --q_cta_size $q_cta_size \
    --k_cta_size $k_cta_size \
    --sparsity $sparsity \
    --prompt_indices $PROMPT_INDICES

pattern="dense"
first_times_fp=1
first_layers_fp=1
output_dir="result/dense_org"
output_feature="Res_${resolution}"
python wan_i2v_inference_multi.py \
    --model_id "Wan-AI/Wan2.2-I2V-A14B-Diffusers" \
    --prompt "${prompt}" \
    --seed 0 \
    --num_inference_steps $infer_step \
    --pattern $pattern \
    --first_times_fp $first_times_fp \
    --first_layers_fp $first_layers_fp \
    --output_file "${output_dir}/${output_feature}/${prompt_id}.mp4" \
    --logging_file "${output_dir}/${output_feature}/0.jsonl" \
    --output_dir "${output_dir}/${output_feature}" \
    --image_prompt_dir "../data/vbench/center_crop_1280x720/" \
    --cache_dir "../diffusers_models/" \
    --prompt_indices $PROMPT_INDICES