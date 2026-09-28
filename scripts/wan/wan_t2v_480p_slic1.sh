# export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/ubuntu/.local/lib/python3.10/site-packages/libcuvs/lib64/
# export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/lib/python3.10/dist-packages/libcuvs/lib64/
CUDA_LAUNCH_BLOCKING=1
TORCH_USE_CUDA_DSA=1

resolution="480p"
infer_step=50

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

PROMPT_IDS=(048 085 122 162 173 186 187 194 205 224 283 299 315 346 365 400 432 434 439 446 457 477 479 480 482 495 524 526 569 594)
PROMPT_IDS=(048)
PROMPT_INDICES="0,6,12,35,36,44,46,54,57,59,135,160,174,202,215,228,230,240,243,244,246,297,301,313,321,322,349,356,364,366,369,371,383,388,397,405,412,435,446,465,468,479,482,516,521,550,580,581,583,586"

pattern="SLIC"
first_times_fp=0.2
first_layers_fp=0.03
kmeans_iter_init=10
kmeans_iter_step=1
top_p_k=0.9
min_kc_ratio=0.1
num_subsets=5120
full_clustering_interval=2
output_dir="../../PilotAttention/result/temp/wan2.2_slic_window_subset"
output_dir="result/temp"
# output_feature="Res_${resolution}_GridQ844K822_Window367_subset5120_Ada_RefModeFirst"
output_feature="Res_${resolution}_GridQ844K822_Window367_subset5120_MergeQ"
# output_feature="Res_${resolution}_GridQ844K822_Window367_subset${num_subsets}_Interval${full_clustering_interval}_MergeQ_CentroidInjection30"
for prompt_id in "${PROMPT_IDS[@]}"; do
    output_file="${output_dir}/${output_feature}/${prompt_id}.mp4"
    if [ -f "$output_file" ]; then
        echo "   ⏭️ ID $prompt_id already exists, skipping."
        continue
    fi
    echo "▶️ [Baseline] Processing Prompt ID: $prompt_id"
    prompt_file="examples/PenguinVideoBenchmark/${prompt_id}.txt"
    prompt=$(cat "$prompt_file")
    python wan_t2v_inference2.py \
        --model_id "Wan-AI/Wan2.2-T2V-A14B-Diffusers" \
        --prompt "${prompt}" \
        --height 480 \
        --width 832 \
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
        --output_file "$output_file" \
        --logging_file "${output_dir}/${output_feature}/${prompt_id}.jsonl" \
        --output_dir "${output_dir}/${output_feature}" \
        --cache_dir "../../diffusers_models/" \
        --q_grid_size 8 4 4 \
        --k_grid_size 8 2 2 \
        --q_window_size 3 6 7 \
        --k_window_size 3 6 7 \
        --num_subsets $num_subsets \
        --full_clustering_interval $full_clustering_interval \
        --prompt_indices $PROMPT_INDICES
    if [ $? -eq 0 ]; then
        echo "   ✅ ID $prompt_id done."
    else
        echo "   ❌ ID $prompt_id failed." >&2
    fi
done

pattern="SLIC"
first_times_fp=1
first_layers_fp=1
kmeans_iter_init=10
kmeans_iter_step=1
top_p_k=0.9
min_kc_ratio=0.1
num_subsets=5120
full_clustering_interval=2
output_dir="../../PilotAttention/result/temp/dense"
# output_feature="Res_${resolution}_GridQ844K822_Window367_subset5120_Ada_RefModeFirst"
output_feature="Res_${resolution}"
# output_feature="Res_${resolution}_GridQ844K822_Window367_subset${num_subsets}_Interval${full_clustering_interval}_MergeQ_CentroidInjection30"
for prompt_id in "${PROMPT_IDS[@]}"; do
    output_file="${output_dir}/${output_feature}/${prompt_id}.mp4"
    if [ -f "$output_file" ]; then
        echo "   ⏭️ ID $prompt_id already exists, skipping."
        continue
    fi
    echo "▶️ [Baseline] Processing Prompt ID: $prompt_id"
    prompt_file="examples/PenguinVideoBenchmark/${prompt_id}.txt"
    prompt=$(cat "$prompt_file")
    python wan_t2v_inference.py \
        --model_id "Wan-AI/Wan2.2-T2V-A14B-Diffusers" \
        --prompt "${prompt}" \
        --height 480 \
        --width 832 \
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
        --output_file "$output_file" \
        --logging_file "${output_dir}/${output_feature}/${prompt_id}.jsonl" \
        --output_dir "${output_dir}/${output_feature}" \
        --cache_dir "../../diffusers_models/" \
        --q_grid_size 8 4 4 \
        --k_grid_size 8 2 2 \
        --q_window_size 3 6 7 \
        --k_window_size 3 6 7 \
        --num_subsets $num_subsets \
        --full_clustering_interval $full_clustering_interval
    if [ $? -eq 0 ]; then
        echo "   ✅ ID $prompt_id done."
    else
        echo "   ❌ ID $prompt_id failed." >&2
    fi
done

pattern="dense"
first_times_fp=1
first_layers_fp=1
kmeans_iter_init=10
kmeans_iter_step=1
top_p_k=0.9
min_kc_ratio=0.1
num_subsets=5120
full_clustering_interval=2
output_dir="../../PilotAttention/result/temp/dense_org"
# output_feature="Res_${resolution}_GridQ844K822_Window367_subset5120_Ada_RefModeFirst"
output_feature="Res_${resolution}"
# output_feature="Res_${resolution}_GridQ844K822_Window367_subset${num_subsets}_Interval${full_clustering_interval}_MergeQ_CentroidInjection30"
for prompt_id in "${PROMPT_IDS[@]}"; do
    output_file="${output_dir}/${output_feature}/${prompt_id}.mp4"
    if [ -f "$output_file" ]; then
        echo "   ⏭️ ID $prompt_id already exists, skipping."
        continue
    fi
    echo "▶️ [Baseline] Processing Prompt ID: $prompt_id"
    prompt_file="examples/PenguinVideoBenchmark/${prompt_id}.txt"
    prompt=$(cat "$prompt_file")
    python wan_t2v_inference.py \
        --model_id "Wan-AI/Wan2.2-T2V-A14B-Diffusers" \
        --prompt "${prompt}" \
        --height 480 \
        --width 832 \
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
        --output_file "$output_file" \
        --logging_file "${output_dir}/${output_feature}/${prompt_id}.jsonl" \
        --output_dir "${output_dir}/${output_feature}" \
        --cache_dir "../../diffusers_models/" \
        --q_grid_size 8 4 4 \
        --k_grid_size 8 2 2 \
        --q_window_size 3 6 7 \
        --k_window_size 3 6 7 \
        --num_subsets $num_subsets \
        --full_clustering_interval $full_clustering_interval
    if [ $? -eq 0 ]; then
        echo "   ✅ ID $prompt_id done."
    else
        echo "   ❌ ID $prompt_id failed." >&2
    fi
done

# pattern="SLIC"
# first_times_fp=0.2
# first_layers_fp=0.03
# kmeans_iter_init=10
# kmeans_iter_step=1
# top_p_k=0.9
# min_kc_ratio=0.1
# num_subsets=5120
# full_clustering_interval=2
# output_dir="../../PilotAttention/result/slic_window_subset"
# # output_feature="Res_${resolution}_GridQ844K822_Window367_subset5120_Ada_RefModeFirst"
# output_feature="Res_${resolution}_GridQ844K822_Window367_subset${num_subsets}_Interval${full_clustering_interval}_MergeQ_CentroidInjection20"
# for prompt_id in "${PROMPT_IDS[@]}"; do
#     output_file="${output_dir}/${output_feature}/${prompt_id}.mp4"
#     if [ -f "$output_file" ]; then
#         echo "   ⏭️ ID $prompt_id already exists, skipping."
#         continue
#     fi
#     echo "▶️ [Baseline] Processing Prompt ID: $prompt_id"
#     prompt_file="examples/PenguinVideoBenchmark/${prompt_id}.txt"
#     prompt=$(cat "$prompt_file")
#     python wan_t2v_inference.py \
#         --model_id "Wan-AI/Wan2.1-T2V-14B-Diffusers" \
#         --prompt "${prompt}" \
#         --height 480 \
#         --width 832 \
#         --seed 0 \
#         --num_inference_steps $infer_step \
#         --pattern $pattern \
#         --num_q_centroids $qc_kmeans \
#         --num_k_centroids $kc_kmeans \
#         --top_p_kmeans $top_p_k \
#         --min_kc_ratio $min_kc_ratio \
#         --kmeans_iter_init $kmeans_iter_init \
#         --kmeans_iter_step $kmeans_iter_step \
#         --first_times_fp $first_times_fp \
#         --first_layers_fp $first_layers_fp \
#         --output_file "$output_file" \
#         --logging_file "${output_dir}/${output_feature}/${prompt_id}.jsonl" \
#         --output_dir "${output_dir}/${output_feature}" \
#         --cache_dir "../../diffusers_models/" \
#         --q_grid_size 8 4 4 \
#         --k_grid_size 8 2 2 \
#         --q_window_size 3 6 7 \
#         --k_window_size 3 6 7 \
#         --num_subsets $num_subsets \
#         --full_clustering_interval $full_clustering_interval \
#         --q_subset_iter 1 \
#         --k_subset_iter 1 \
#         --centroid_injection True \
#         --centroid_injection_step_threshold 20
#     if [ $? -eq 0 ]; then
#         echo "   ✅ ID $prompt_id done."
#     else
#         echo "   ❌ ID $prompt_id failed." >&2
#     fi
# done

# pattern="SLIC"
# first_times_fp=0.2
# first_layers_fp=0.03
# kmeans_iter_init=10
# kmeans_iter_step=1
# top_p_k=0.85
# min_kc_ratio=0.15
# num_subsets=5120
# full_clustering_interval=2
# output_dir="../../PilotAttention/result/slic_window_subset"
# # output_feature="Res_${resolution}_GridQ844K822_Window367_subset5120_Ada_RefModeFirst"
# output_feature="Res_${resolution}_GridQ844K822_Window367_subset${num_subsets}_Interval${full_clustering_interval}_MergeQ_slicStep${kmeans_iter_step}_SubsetUpdateCentroid_SepCfg_TopP${top_p_k}_MinKcRatio${min_kc_ratio}"
# for prompt_id in "${PROMPT_IDS[@]}"; do
#     output_file="${output_dir}/${output_feature}/${prompt_id}.mp4"
#     if [ -f "$output_file" ]; then
#         echo "   ⏭️ ID $prompt_id already exists, skipping."
#         continue
#     fi
#     echo "▶️ [Baseline] Processing Prompt ID: $prompt_id"
#     prompt_file="examples/PenguinVideoBenchmark/${prompt_id}.txt"
#     prompt=$(cat "$prompt_file")
#     python wan_t2v_inference.py \
#         --model_id "Wan-AI/Wan2.1-T2V-14B-Diffusers" \
#         --prompt "${prompt}" \
#         --height 480 \
#         --width 832 \
#         --seed 0 \
#         --num_inference_steps $infer_step \
#         --pattern $pattern \
#         --num_q_centroids $qc_kmeans \
#         --num_k_centroids $kc_kmeans \
#         --top_p_kmeans $top_p_k \
#         --min_kc_ratio $min_kc_ratio \
#         --kmeans_iter_init $kmeans_iter_init \
#         --kmeans_iter_step $kmeans_iter_step \
#         --first_times_fp $first_times_fp \
#         --first_layers_fp $first_layers_fp \
#         --output_file "$output_file" \
#         --logging_file "${output_dir}/${output_feature}/${prompt_id}.jsonl" \
#         --output_dir "${output_dir}/${output_feature}" \
#         --cache_dir "../../diffusers_models/" \
#         --q_grid_size 8 4 4 \
#         --k_grid_size 8 2 2 \
#         --q_window_size 3 6 7 \
#         --k_window_size 3 6 7 \
#         --num_subsets $num_subsets \
#         --full_clustering_interval $full_clustering_interval \
#         --q_subset_iter 1 \
#         --k_subset_iter 1 
#     if [ $? -eq 0 ]; then
#         echo "   ✅ ID $prompt_id done."
#     else
#         echo "   ❌ ID $prompt_id failed." >&2
#     fi
# done

# pattern="SLIC"
# first_times_fp=0.2
# first_layers_fp=0.03
# kmeans_iter_init=10
# kmeans_iter_step=1
# top_p_k=0.8
# min_kc_ratio=0.15
# num_subsets=5120
# full_clustering_interval=2
# output_dir="../../PilotAttention/result/slic_window_subset"
# # output_feature="Res_${resolution}_GridQ844K822_Window367_subset5120_Ada_RefModeFirst"
# output_feature="Res_${resolution}_GridQ844K822_Window367_subset${num_subsets}_Interval${full_clustering_interval}_MergeQ_slicStep${kmeans_iter_step}_SubsetUpdateCentroid_SepCfg_TopP${top_p_k}_MinKcRatio${min_kc_ratio}"
# for prompt_id in "${PROMPT_IDS[@]}"; do
#     output_file="${output_dir}/${output_feature}/${prompt_id}.mp4"
#     if [ -f "$output_file" ]; then
#         echo "   ⏭️ ID $prompt_id already exists, skipping."
#         continue
#     fi
#     echo "▶️ [Baseline] Processing Prompt ID: $prompt_id"
#     prompt_file="examples/PenguinVideoBenchmark/${prompt_id}.txt"
#     prompt=$(cat "$prompt_file")
#     python wan_t2v_inference.py \
#         --model_id "Wan-AI/Wan2.1-T2V-14B-Diffusers" \
#         --prompt "${prompt}" \
#         --height 480 \
#         --width 832 \
#         --seed 0 \
#         --num_inference_steps $infer_step \
#         --pattern $pattern \
#         --num_q_centroids $qc_kmeans \
#         --num_k_centroids $kc_kmeans \
#         --top_p_kmeans $top_p_k \
#         --min_kc_ratio $min_kc_ratio \
#         --kmeans_iter_init $kmeans_iter_init \
#         --kmeans_iter_step $kmeans_iter_step \
#         --first_times_fp $first_times_fp \
#         --first_layers_fp $first_layers_fp \
#         --output_file "$output_file" \
#         --logging_file "${output_dir}/${output_feature}/${prompt_id}.jsonl" \
#         --output_dir "${output_dir}/${output_feature}" \
#         --cache_dir "../../diffusers_models/" \
#         --q_grid_size 8 4 4 \
#         --k_grid_size 8 2 2 \
#         --q_window_size 3 6 7 \
#         --k_window_size 3 6 7 \
#         --num_subsets $num_subsets \
#         --full_clustering_interval $full_clustering_interval \
#         --q_subset_iter 1 \
#         --k_subset_iter 1 
#     if [ $? -eq 0 ]; then
#         echo "   ✅ ID $prompt_id done."
#     else
#         echo "   ❌ ID $prompt_id failed." >&2
#     fi
# done

# merge_margin=128
# pattern="SLIC"
# first_times_fp=0.2
# first_layers_fp=0.03
# output_dir="result/slic_window_subset"
# output_feature="Res_${resolution}_GridQ844K822_Window367_subset5120_Ada_RefModeFirst"
# output_feature="Res_${resolution}_GridQ844K822_Window367_subset5120_Interval5_MergeQ_MergeMargin${merge_margin}"
# for prompt_id in "${PROMPT_IDS[@]}"; do
#     output_file="${output_dir}/${output_feature}/${prompt_id}.mp4"
#     if [ -f "$output_file" ]; then
#         echo "   ⏭️ ID $prompt_id already exists, skipping."
#         continue
#     fi
#     echo "▶️ [Baseline] Processing Prompt ID: $prompt_id"
#     prompt_file="examples/PenguinVideoBenchmark/${prompt_id}.txt"
#     prompt=$(cat "$prompt_file")
#     python wan_t2v_inference.py \
#         --model_id "Wan-AI/Wan2.1-T2V-14B-Diffusers" \
#         --prompt "${prompt}" \
#         --height 480 \
#         --width 832 \
#         --seed 0 \
#         --num_inference_steps $infer_step \
#         --pattern $pattern \
#         --num_q_centroids $qc_kmeans \
#         --num_k_centroids $kc_kmeans \
#         --top_p_kmeans $top_p_k \
#         --min_kc_ratio $min_kc_ratio \
#         --kmeans_iter_init $kmeans_iter_init \
#         --kmeans_iter_step $kmeans_iter_step \
#         --first_times_fp $first_times_fp \
#         --first_layers_fp $first_layers_fp \
#         --output_file "$output_file" \
#         --logging_file "${output_dir}/${output_feature}/${prompt_id}.jsonl" \
#         --output_dir "${output_dir}/${output_feature}" \
#         --cache_dir "../diffusers_models/" \
#         --q_grid_size 8 4 4 \
#         --k_grid_size 8 2 2 \
#         --q_window_size 3 6 7 \
#         --k_window_size 3 6 7 \
#         --search_radius 2 \
#         --num_subsets 5120 \
#         --full_clustering_interval 5 \
#         --dist_ref_mode min \
#         --q_subset_iter 1 \
#         --k_subset_iter 1 \
#         --merge_margin $merge_margin
#     if [ $? -eq 0 ]; then
#         echo "   ✅ ID $prompt_id done."
#     else
#         echo "   ❌ ID $prompt_id failed." >&2
#     fi
# done


# # # pattern="SLIC"
# # # first_times_fp=0.2
# # # first_layers_fp=0.03
# # # output_dir="result/slic_window_triton"
# # # output_feature="Res_${resolution}_GridQ844K822_Window367"
# # # python wan_t2v_inference2.py \
# # #     --model_id "Wan-AI/Wan2.1-T2V-14B-Diffusers" \
# # #     --prompt "${prompt}" \
# # #     --height 480 \
# # #     --width 832 \
# # #     --seed 0 \
# # #     --num_inference_steps $infer_step \
# # #     --pattern $pattern \
# # #     --num_q_centroids $qc_kmeans \
# # #     --num_k_centroids $kc_kmeans \
# # #     --top_p_kmeans $top_p_k \
# # #     --min_kc_ratio $min_kc_ratio \
# # #     --kmeans_iter_init $kmeans_iter_init \
# # #     --kmeans_iter_step $kmeans_iter_step \
# # #     --first_times_fp $first_times_fp \
# # #     --first_layers_fp $first_layers_fp \
# # #     --output_file "${output_dir}/${output_feature}/${prompt_id}-0.mp4" \
# # #     --logging_file "${output_dir}/${output_feature}/0.jsonl" \
# # #     --output_dir "${output_dir}/${output_feature}" \
# # #     --cache_dir "../diffusers_models/" \
# # #     --num_samples 30 \
# #     --q_grid_size 8 4 4 \
# #     --k_grid_size 8 2 2 \
# #     --q_window_size 3 6 7 \
# #     --k_window_size 3 6 7 \
# #     --search_radius 2

# prompt_id=048
# prompt_file="examples/PenguinVideoBenchmark/${prompt_id}.txt"
# prompt=$(cat "$prompt_file")
# pattern="SAP"
# first_times_fp=0.2
# first_layers_fp=0.03
# output_dir="result/temp/svg2/"
# output_feature="Res_${resolution}"
# python wan_t2v_inference.py \
#     --model_id "Wan-AI/Wan2.1-T2V-14B-Diffusers" \
#     --prompt "${prompt}" \
#     --height 480 \
#     --width 832 \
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
#     --output_file "${output_dir}/${output_feature}/${prompt_id}-0.mp4" \
#     --logging_file "${output_dir}/${output_feature}/0.jsonl" \
#     --output_dir "${output_dir}/${output_feature}" \
#     --cache_dir "../diffusers_models/"