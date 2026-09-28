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

PROMPT_INDICES="0,6,12,35,36,44,46,54,57,59,135,160,174,202,215" #,228,230,240,243,244,246,297,301,313,321,322,349,356,364,366,369,371,383,388,397,405,412,435,446,465,468,479,482,516,521,550,580,581,583,586"

pattern="SLIC"
first_times_fp=1
first_layers_fp=1
kmeans_iter_init=10
kmeans_iter_step=1
num_subsets=12288
full_clustering_interval=2
output_dir="result/hyvideo/dense"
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
    --num_samples 1 \
    --q_grid_size 9 6 6 \
    --k_grid_size 11 3 3 \
    --q_window_size 3 6 7 \
    --k_window_size 3 6 7 \
    --num_subsets $num_subsets \
    --full_clustering_interval $full_clustering_interval \
    --prompt_indices $PROMPT_INDICES

pattern="SAP"
first_times_fp=0.2
first_layers_fp=0.03
kmeans_iter_init=50
kmeans_iter_step=2
output_dir="result/hyvideo/sap"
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
    --prompt_indices $PROMPT_INDICES
    

pattern="SLIC"
first_times_fp=0.2
first_layers_fp=0.03
kmeans_iter_init=10
kmeans_iter_step=1
num_subsets=18432
full_clustering_interval=2
output_dir="result/hyvideo/slic_window_subset"
output_feature="Res_${resolution}_GridQ1155K1133_Window388_Subset${num_subsets}_Cmax3072"
python hyvideo_t2v_inference_multi.py \
    --model_id "tencent/HunyuanVideo" \
    --prompt "${prompt}" \
    --height 720 \
    --width 1280 \
    --resolution $resolution \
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
    --num_samples 1 \
    --q_grid_size 11 5 5 \
    --k_grid_size 11 3 3 \
    --q_window_size 3 8 8 \
    --k_window_size 3 8 8 \
    --num_subsets $num_subsets \
    --full_clustering_interval $full_clustering_interval \
    --k_cta_size 96 \
    --merge_max_cluster_size 3072 \
    --prompt_indices $PROMPT_INDICES


pattern="SLIC"
first_times_fp=0.2
first_layers_fp=0.03
kmeans_iter_init=10
kmeans_iter_step=1
num_subsets=18432
full_clustering_interval=2
output_dir="result/hyvideo/slic_window_subset"
output_feature="Res_${resolution}_GridQ1155K744_Window388_Subset${num_subsets}_Cmax3072"
python hyvideo_t2v_inference_multi.py \
    --model_id "tencent/HunyuanVideo" \
    --prompt "${prompt}" \
    --height 720 \
    --width 1280 \
    --resolution $resolution \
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
    --num_samples 1 \
    --q_grid_size 11 5 5 \
    --k_grid_size 7 4 4 \
    --q_window_size 3 8 8 \
    --k_window_size 3 8 8 \
    --num_subsets $num_subsets \
    --full_clustering_interval $full_clustering_interval \
    --k_cta_size 96 \
    --merge_max_cluster_size 3072 \
    --prompt_indices $PROMPT_INDICES

pattern="SLIC"
first_times_fp=0.2
first_layers_fp=0.03
kmeans_iter_init=10
kmeans_iter_step=1
num_subsets=18432
full_clustering_interval=2
output_dir="result/hyvideo/slic_window_subset"
output_feature="Res_${resolution}_GridQ966K1133_Window388_Subset${num_subsets}_Cmax3072"
python hyvideo_t2v_inference_multi.py \
    --model_id "tencent/HunyuanVideo" \
    --prompt "${prompt}" \
    --height 720 \
    --width 1280 \
    --resolution $resolution \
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
    --num_samples 1 \
    --q_grid_size 9 6 6 \
    --k_grid_size 11 3 3 \
    --q_window_size 3 8 8 \
    --k_window_size 3 8 8 \
    --num_subsets $num_subsets \
    --full_clustering_interval $full_clustering_interval \
    --k_cta_size 96 \
    --merge_max_cluster_size 3072 \
    --prompt_indices $PROMPT_INDICES

pattern="SLIC"
first_times_fp=0.2
first_layers_fp=0.03
kmeans_iter_init=10
kmeans_iter_step=1
num_subsets=18432
full_clustering_interval=2
output_dir="result/hyvideo/slic_window_subset"
output_feature="Res_${resolution}_GridQ966K744_Window388_Subset${num_subsets}_Cmax3072"
python hyvideo_t2v_inference_multi.py \
    --model_id "tencent/HunyuanVideo" \
    --prompt "${prompt}" \
    --height 720 \
    --width 1280 \
    --resolution $resolution \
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
    --num_samples 1 \
    --q_grid_size 9 6 6 \
    --k_grid_size 7 4 4 \
    --q_window_size 3 8 8 \
    --k_window_size 3 8 8 \
    --num_subsets $num_subsets \
    --full_clustering_interval $full_clustering_interval \
    --k_cta_size 96 \
    --merge_max_cluster_size 3072 \
    --prompt_indices $PROMPT_INDICES

pattern="dense"
first_times_fp=1
first_layers_fp=1
kmeans_iter_init=10
kmeans_iter_step=1
num_subsets=12288
full_clustering_interval=2
output_dir="result/hyvideo/dense"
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
    --num_samples 1 \
    --q_grid_size 9 6 6 \
    --k_grid_size 11 3 3 \
    --q_window_size 3 6 7 \
    --k_window_size 3 6 7 \
    --num_subsets $num_subsets \
    --full_clustering_interval $full_clustering_interval \
    --prompt_indices $PROMPT_INDICES