import argparse
import os
import re
import warnings

import av
import numpy as np
import pandas as pd
import torch
from lpips import LPIPS as LPIPSNet
from piq import psnr as PSNR
from piq import ssim as SSIM

warnings.filterwarnings("ignore")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
lpips_model = LPIPSNet(net="alex").to(device).eval()


def calculate_video_metrics(path_a, path_b):
    """
    Compute frame-wise PIQ-PSNR, PIQ-SSIM, and LPIPS averages for two videos.
    PSNR and SSIM operate on [0, 1] tensors, while LPIPS operates on [-1, 1].
    """
    psnr_scores = []
    ssim_scores = []
    lpips_scores = []

    try:
        container_a = av.open(path_a)
        container_b = av.open(path_b)

        stream_a = next(stream for stream in container_a.streams if stream.type == "video")
        stream_b = next(stream for stream in container_b.streams if stream.type == "video")

        frames_a = container_a.decode(stream_a)
        frames_b = container_b.decode(stream_b)
    except Exception as e:
        print(f"Error: failed to open video files with PyAV: {e}")
        return None, None, None

    for frame_a, frame_b in zip(frames_a, frames_b):
        np_img_a = np.array(frame_a.to_image()).astype(np.float32)
        np_img_b = np.array(frame_b.to_image()).astype(np.float32)

        tensor_a = torch.from_numpy(np_img_a / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        tensor_b = torch.from_numpy(np_img_b / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)

        if tensor_a.shape != tensor_b.shape:
            print("Warning: frame shapes do not match. Skipping this frame.")
            continue

        with torch.no_grad():
            current_psnr = PSNR(tensor_a, tensor_b, data_range=1.0)
            current_ssim = SSIM(tensor_a, tensor_b, data_range=1.0)
            current_lpips = lpips_model(tensor_a * 2 - 1, tensor_b * 2 - 1)

        psnr_scores.append(current_psnr.item())
        ssim_scores.append(current_ssim.item())
        lpips_scores.append(current_lpips.item())

    if not psnr_scores:
        print("Error: no valid metric scores were produced.")
        return None, None, None

    return np.mean(psnr_scores), np.mean(ssim_scores), np.mean(lpips_scores)


def find_common_videos(folder1_path, folder2_path):
    """
    Find shared video files matching the 000.mp4 naming pattern in two folders.
    Returns a list of (index, filename) tuples.
    """
    print("--- Reading shared files from 2 folders ---")

    files1 = set(os.listdir(folder1_path))
    files2 = set(os.listdir(folder2_path))
    common_files_set = files1 & files2

    video_files_with_index = []
    for filename in sorted(common_files_set):
        if re.match(r"^\d{3,}\.mp4$", filename):
            try:
                index = int(filename.split(".")[0])
                video_files_with_index.append((index, filename))
            except ValueError:
                continue

    print(f"Found {len(video_files_with_index)} shared video files.")
    print(f"Shared files: {[filename for _, filename in video_files_with_index]}")
    return video_files_with_index



def run_metric_analysis(reference_folder, target_folder):
    """
    Compare a reference folder against one target folder and report the metrics.
    """

    print("\n=================================================")
    print(f"Comparing reference: {reference_folder}")
    print(f"Against target:      {target_folder}")
    print("=================================================")

    common_videos_indexed = find_common_videos(reference_folder, target_folder)
    if not common_videos_indexed:
        print("Warning: no shared videos were found for this comparison.")
        return None, None

    print("--- Starting metric computation ---")
    results = []

    for index, filename in common_videos_indexed:
        path_ref = os.path.join(reference_folder, filename)
        path_target = os.path.join(target_folder, filename)

        psnr_val, ssim_val, lpips_val = calculate_video_metrics(path_ref, path_target)
        if None in (psnr_val, ssim_val, lpips_val):
            print(f"  Skipping index {index:03d} due to metric calculation failure.")
            continue

        results.append(
            {
                "Video_Index": index,
                "PSNR": psnr_val,
                "SSIM": ssim_val,
                "LPIPS": lpips_val,
            }
        )
        print(
            f"  Index {index:03d} done: "
            f"PSNR={psnr_val:.4f} SSIM={ssim_val:.4f} LPIPS={lpips_val:.4f}"
        )

    if not results:
        print("Warning: no valid comparison results were produced.")
        return None, None

    df_results = pd.DataFrame(results).sort_values(by="Video_Index").reset_index(drop=True)

    avg_psnr = df_results["PSNR"].mean()
    avg_ssim = df_results["SSIM"].mean()
    avg_lpips = df_results["LPIPS"].mean()

    print("\n=============================================")
    print(f"Final average metrics across {len(df_results)} videos")
    print(f"Average PSNR:  {avg_psnr:.4f} (higher is better)")
    print(f"Average SSIM:  {avg_ssim:.4f} (higher is better)")
    print(f"Average LPIPS: {avg_lpips:.4f} (lower is better)")
    print("=============================================")

    df_results_formatted = df_results.copy()
    df_results_formatted["PSNR"] = df_results_formatted["PSNR"].map(lambda x: f"{x:.4f}")
    df_results_formatted["SSIM"] = df_results_formatted["SSIM"].map(lambda x: f"{x:.4f}")
    df_results_formatted["LPIPS"] = df_results_formatted["LPIPS"].map(lambda x: f"{x:.4f}")

    print("--- Metric computation finished ---")

    return df_results_formatted


def parse_args():
    parser = argparse.ArgumentParser(description="Compare video metrics between one reference folder and multiple target folders.")
    parser.add_argument(
        "--reference-folder",
        default="result/dense/Res_480p/",
        help="Reference folder containing baseline videos.",
    )
    parser.add_argument(
        "--target-folders",
        nargs="+",
        default=[
            "result/slic_triton/Res_480p_GridQ844K822_SR2/",
            "result/slic_window_triton/Res_480p_GridQ844K822_Window367/",
        ],
        help="One or more target folders to compare against the reference folder.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    all_results = {}
    for target_folder in args.target_folders:
        df_metrics = run_metric_analysis(
            args.reference_folder,
            target_folder,
        )
        if df_metrics is None:
            continue

        all_results[target_folder] = df_metrics
        print("\n[Metrics preview]")
        print(df_metrics)

    return all_results


if __name__ == "__main__":
    main()
