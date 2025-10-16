#!/usr/bin/env python3
# inference.py — Benchmark-ready VGG inference script
# ---------------------------------------------------
# This script performs inference on a single image using a pretrained VGG model,
# measures performance over multiple iterations, and reports timing statistics.

import argparse
import time
import torch

from utils import build_model, load_pretrained_state_dict, preprocess_one_image, load_class_label


def main():
    parser = argparse.ArgumentParser(description="VGG Inference Benchmark")
    parser.add_argument("--model_arch_name", type=str, default="vgg19", help="VGG model variant")
    parser.add_argument("--model_num_classes", type=int, default=1000)
    parser.add_argument("--model_weights_path", type=str, required=True, help="Path to pretrained weights")
    parser.add_argument("--image_path", type=str, required=True, help="Path to input image")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--class_label_file", type=str, default="imagenet_class_index.json")
    parser.add_argument("--range_norm", action="store_true")
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--mean_normalize", action="store_true")
    parser.add_argument("--std_normalize", action="store_true")
    parser.add_argument("--num_iters", type=int, default=100, help="Number of timed inference iterations")
    args = parser.parse_args()

    device = torch.device(args.device)
    class_label_map = load_class_label(args.class_label_file, args.model_num_classes)

    # --- Build and load pretrained model ---
    vgg_model = build_model(args.model_arch_name, args.model_num_classes, device)
    vgg_model = load_pretrained_state_dict(vgg_model, args.model_weights_path)
    vgg_model.eval()

    # --- Preprocess image ---
    tensor = preprocess_one_image(
        args.image_path,
        args.image_size,
        args.range_norm,
        args.half,
        args.mean_normalize,
        args.std_normalize,
        device,
    )

    # --- Warm-up iterations (stabilize cache, JIT, etc.) ---
    with torch.no_grad():
        for _ in range(5):
            _ = vgg_model(tensor)

    # --- Timed inference loop ---
    print(f"\nStarting timed inference loop ({args.num_iters} iterations)...")
    start = time.time()
    with torch.no_grad():
        for _ in range(args.num_iters):
            _ = vgg_model(tensor)
    end = time.time()

    elapsed = end - start
    fps = args.num_iters / elapsed

    print(f"\nProcessed {args.num_iters} frames in {elapsed:.4f} s ({fps:.4f} FPS)")

    # --- Example: show top-5 predictions from the last inference ---
    output = vgg_model(tensor)
    _, indices = torch.sort(output, descending=True)
    top5_idx = indices[0][:5].tolist()
    print("\nTop-5 predictions:")
    for i in top5_idx:
        print(f"  {class_label_map[i]}")

    print("\nDone. You can now run this with perf to compute FPC.")


if __name__ == "__main__":
    main()
