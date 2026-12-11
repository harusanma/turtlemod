import argparse
import glob
import os
import re
from importlib import import_module

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from basicsr.utils.options import parse


def natural_sort_key(path):
    base = os.path.basename(path)
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', base)]


def load_raw_as_4ch(path, height, width, max_val):
    img = np.fromfile(path, dtype=np.uint16)
    expected = height * width
    if img.size != expected:
        raise ValueError(
            f"RAW size mismatch for {path}: got {img.size} uint16 elements, "
            f"expected {expected} ({height}x{width})."
        )
    img = img.reshape((height, width)).astype(np.float32) / max_val
    tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    return F.pixel_unshuffle(tensor, 2)  # (1, 4, H/2, W/2)


def save_4ch_as_raw(tensor, out_path, max_val):
    # tensor: (1, 4, H/2, W/2) in [0, 1]
    unpacked = F.pixel_shuffle(tensor.clamp(0.0, 1.0), 2)  # (1, 1, H, W)
    arr = unpacked[0, 0].detach().cpu().numpy()
    arr_u16 = np.clip(np.round(arr * max_val), 0, max_val).astype(np.uint16)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    arr_u16.tofile(out_path)


def run_inference_patched(
    img_prev,
    img_curr,
    model,
    device,
    tile,
    tile_overlap,
    prev_patch_dict_k=None,
    prev_patch_dict_v=None,
    img_multiple_of=8,
):
    _, _, height, width = img_curr.shape
    padh = (img_multiple_of - height % img_multiple_of) % img_multiple_of
    padw = (img_multiple_of - width % img_multiple_of) % img_multiple_of

    img_curr_pad = F.pad(img_curr, (0, padw, 0, padh), mode='reflect')
    img_prev_pad = F.pad(img_prev, (0, padw, 0, padh), mode='reflect')

    b, c, h, w = img_curr_pad.shape
    tile = min(tile, h, w)
    assert tile % img_multiple_of == 0, f"tile size ({tile}) must be a multiple of {img_multiple_of}"

    stride = max(1, tile - tile_overlap)
    h_idx_list = list(range(0, h - tile, stride)) + [h - tile]
    w_idx_list = list(range(0, w - tile, stride)) + [w - tile]

    E = torch.zeros(b, c, h, w, dtype=img_curr_pad.dtype)
    W = torch.zeros_like(E)

    patch_dict_k = {}
    patch_dict_v = {}
    for h_idx in h_idx_list:
        for w_idx in w_idx_list:
            key = f"{h_idx}-{w_idx}"
            in_curr = img_curr_pad[..., h_idx:h_idx + tile, w_idx:w_idx + tile]
            in_prev = img_prev_pad[..., h_idx:h_idx + tile, w_idx:w_idx + tile]

            x = torch.cat([in_prev.unsqueeze(1), in_curr.unsqueeze(1)], dim=1).to(device)

            if prev_patch_dict_k is not None and prev_patch_dict_v is not None:
                old_k = [t.to(device) if t is not None else None for t in prev_patch_dict_k[key]]
                old_v = [t.to(device) if t is not None else None for t in prev_patch_dict_v[key]]
            else:
                old_k, old_v = None, None

            out_patch, k_c, v_c = model(x.float(), old_k, old_v)
            patch_dict_k[key] = [t.detach().cpu() if t is not None else None for t in k_c]
            patch_dict_v[key] = [t.detach().cpu() if t is not None else None for t in v_c]

            out_patch = out_patch.detach().cpu()
            E[..., h_idx:h_idx + tile, w_idx:w_idx + tile].add_(out_patch)
            W[..., h_idx:h_idx + tile, w_idx:w_idx + tile].add_(1.0)

    restored = E.div_(W).clamp(0.0, 1.0)
    return restored[..., :height, :width], patch_dict_k, patch_dict_v


def run_inference_full(img_prev, img_curr, model, device, k_cache, v_cache, img_multiple_of=8):
    _, _, height, width = img_curr.shape
    padh = (img_multiple_of - height % img_multiple_of) % img_multiple_of
    padw = (img_multiple_of - width % img_multiple_of) % img_multiple_of

    img_curr_pad = F.pad(img_curr, (0, padw, 0, padh), mode='reflect')
    img_prev_pad = F.pad(img_prev, (0, padw, 0, padh), mode='reflect')

    x = torch.cat([img_prev_pad.unsqueeze(1), img_curr_pad.unsqueeze(1)], dim=1).to(device)
    out, k_cache, v_cache = model(x.float(), k_cache, v_cache)
    out = out.detach().cpu().clamp(0.0, 1.0)
    return out[..., :height, :width], k_cache, v_cache


def main():
    parser = argparse.ArgumentParser(description='Turtle Bayer RAW Video Denoising Inference')
    parser.add_argument('--opt', type=str, required=True, help='Path to model option YAML file.')
    parser.add_argument('--weights', type=str, default=None, help='Path to pretrained .pth checkpoint.')
    parser.add_argument('--input_dir', type=str, required=True, help='Directory containing sequential .raw files.')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save denoised .raw files.')
    parser.add_argument('--width', type=int, required=True, help='Width of unpacked 1ch Bayer RAW image.')
    parser.add_argument('--height', type=int, required=True, help='Height of unpacked 1ch Bayer RAW image.')
    parser.add_argument('--bit_depth', type=int, default=10, help='Bit depth of RAW data (e.g., 10 or 12).')
    parser.add_argument('--tile', type=int, default=0, help='Tile size in packed 4ch space (0 = full frame).')
    parser.add_argument('--tile_overlap', type=int, default=32, help='Tile overlap in packed 4ch space.')
    parser.add_argument('--device', type=str, default='cuda', help='Device to run inference on (cuda or cpu).')
    args = parser.parse_args()

    assert args.width % 2 == 0 and args.height % 2 == 0, "RAW width and height must be even for Bayer packing."
    max_val = float((1 << args.bit_depth) - 1)

    # Load model config and instantiate architecture
    opt = parse(args.opt, is_train=False)
    opt['n_colors'] = 4
    arch_module = import_module('basicsr.models.archs.' + opt['model'].lower())
    model = arch_module.make_model(opt)

    device = torch.device(args.device if (args.device == 'cuda' and torch.cuda.is_available()) else 'cpu')
    if args.weights is not None:
        ckpt = torch.load(args.weights, map_location='cpu')
        state_dict = ckpt['params'] if 'params' in ckpt else ckpt
        model.load_state_dict(state_dict, strict=True)
        print(f"Loaded weights from {args.weights}")
    else:
        print("[Warning] --weights not specified; running with uninitialized weights.")

    model = model.to(device)
    model.eval()

    # Collect sequential .raw files
    raw_files = [
        p for p in glob.glob(os.path.join(args.input_dir, '*'))
        if p.lower().endswith('.raw')
    ]
    raw_files.sort(key=natural_sort_key)
    if not raw_files:
        raise FileNotFoundError(f"No .raw files found in {args.input_dir}")

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Found {len(raw_files)} RAW frames ({args.width}x{args.height}, {args.bit_depth}-bit) on {device}")

    prev_frame = None
    k_cache, v_cache = None, None

    with torch.no_grad():
        for raw_path in tqdm(raw_files, desc='Inference'):
            curr_frame = load_raw_as_4ch(raw_path, args.height, args.width, max_val)
            if prev_frame is None:
                prev_frame = curr_frame

            if args.tile > 0:
                out_4ch, k_cache, v_cache = run_inference_patched(
                    prev_frame,
                    curr_frame,
                    model,
                    device,
                    tile=args.tile,
                    tile_overlap=args.tile_overlap,
                    prev_patch_dict_k=k_cache,
                    prev_patch_dict_v=v_cache,
                )
            else:
                out_4ch, k_cache, v_cache = run_inference_full(
                    prev_frame, curr_frame, model, device, k_cache, v_cache
                )

            out_path = os.path.join(args.output_dir, os.path.basename(raw_path))
            save_4ch_as_raw(out_4ch, out_path, max_val)
            prev_frame = curr_frame

    print(f"Saved denoised RAW frames to {args.output_dir}")


if __name__ == '__main__':
    main()
