export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/ubuntu/.local/lib/python3.10/site-packages/libcuvs/lib64/

resolution="480p"
infer_step=50

first_times_fp=0.2
first_layers_fp=0.03

prompt_id=1

prompt=$(cat examples/${prompt_id}/prompt.txt)
image_path="examples/${prompt_id}/image.jpg"

# KMEANS_BLOCK Attention Example
# Define K-means specific parameters
qc_kmeans=300
kc_kmeans=1000
top_p_k=0.9
min_kc_ratio=0.10
kmeans_iter_init=50
kmeans_iter_step=2

pattern="SAP"
# pattern="dense"

# output_dir="../../../dataset/dongyeun/video_outputs/svg2/"
# output_dir="result/wan/t2v/generatorSeed"


first_times_fp=0.2
first_layers_fp=0.03
output_dir="result/wan/t2v/slic"
output_feature="Res_${resolution}_GridQ444K244"
python wan_t2v_inference2.py \
    --model_id "Wan-AI/Wan2.1-T2V-14B-Diffusers" \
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
    --output_file "${output_dir}/${output_feature}/${prompt_id}-0.mp4" \
    --logging_file "${output_dir}/${output_feature}/0.jsonl" \
    --output_dir "${output_dir}/${output_feature}" \
    --cache_dir "/workspace/diffusers_models/" \
    --num_samples 50 \
    --q_grid_size 4 4 4 \
    --k_grid_size 2 4 4

first_times_fp=0.2
first_layers_fp=0.03
output_dir="result/wan/t2v/slic"
output_feature="Res_${resolution}_GridQ288K244"
python wan_t2v_inference2.py \
    --model_id "Wan-AI/Wan2.1-T2V-14B-Diffusers" \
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
    --output_file "${output_dir}/${output_feature}/${prompt_id}-0.mp4" \
    --logging_file "${output_dir}/${output_feature}/0.jsonl" \
    --output_dir "${output_dir}/${output_feature}" \
    --cache_dir "/workspace/diffusers_models/" \
    --num_samples 50 \
    --q_grid_size 2 8 8 \
    --k_grid_size 2 4 4


first_times_fp=1
first_layers_fp=1
output_dir="result/wan/dense3/"
output_feature="Res_${resolution}"
python wan_t2v_inference2.py \
    --model_id "Wan-AI/Wan2.1-T2V-14B-Diffusers" \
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
    --output_file "${output_dir}/${output_feature}/${prompt_id}-0.mp4" \
    --logging_file "${output_dir}/${output_feature}/0.jsonl" \
    --output_dir "${output_dir}/${output_feature}" \
    --cache_dir "/workspace/diffusers_models/" \
    --num_samples 600
