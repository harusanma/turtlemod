import glob
import os
import random
import re
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils import data as data

from basicsr.data.transforms import data_augmentation


def natural_sort_key(path):
    """Sort file paths naturally by numeric substrings (e.g., frame2 < frame10)."""
    base = os.path.basename(path)
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', base)]


class VideoRAWSyntheticNoiseDataset(data.Dataset):
    """Sequential Bayer RAW video dataset with signal-dependent synthetic noise and AGC.

    Directory structure:
        dir_data/
            video_001/
                hogehoge000.raw
                hogehoge001.raw
                ...
            video_002/
                ...

    Reads 1-channel Bayer .raw (uint16) sequences, synthesizes signal-dependent
    Gaussian noise using a luminance-vs-std noise table and AGC, normalizes to [0, 1],
    applies Bayer-phase-preserving geometric augmentation and cropping, and packs
    each frame to 4 channels via pixel_unshuffle(2): (T, 4, H/2, W/2).
    """

    def __init__(self, args, phase):
        super(VideoRAWSyntheticNoiseDataset, self).__init__()
        self.args = args
        self.phase = phase
        self.name = args['name']
        self.n_seq = args['n_sequence']

        # Allow per-phase overrides under args['datasets'][phase]
        phase_opt = args.get('datasets', {}).get(phase, {})

        self.raw_width = phase_opt.get('raw_width', args.get('raw_width', 1920))
        self.raw_height = phase_opt.get('raw_height', args.get('raw_height', 1080))
        self.bit_depth = phase_opt.get('bit_depth', args.get('bit_depth', 10))
        self.max_val = float((1 << self.bit_depth) - 1)

        self.patch_size = phase_opt.get('patch_size', args.get('patch_size', 192))
        self.no_augment = phase_opt.get('no_augment', args.get('no_augment', False))
        self.size_must_mode = phase_opt.get('size_must_mode', args.get('size_must_mode', 8))

        # Noise profile table (luminance values vs noise stddev)
        noise_profile_path = phase_opt.get('noise_profile', args.get('noise_profile', None))
        if noise_profile_path is not None:
            if not os.path.exists(noise_profile_path):
                raise FileNotFoundError(f"noise_profile not found: {noise_profile_path}")
            with open(noise_profile_path, 'r') as f:
                lines = [line.strip() for line in f.readlines() if line.strip()]
                self.values = np.array([float(x) for x in lines[0].split(':')[1].split(',')], dtype=np.float32)
                self.stds = np.array([float(x) for x in lines[1].split(':')[1].split(',')], dtype=np.float32)
        else:
            self.values = None
            self.stds = None
            self.default_noise_std = float(phase_opt.get('default_noise_std', args.get('default_noise_std', 10.0)))

        self.noise_coef = float(phase_opt.get('noise_coef', args.get('noise_coef', 1.0)))

        # AGC settings: 'none', 'fixed', 'random'
        self.agc_mode = phase_opt.get('agc_mode', args.get('agc_mode', 'none'))
        self.agc_fixed = float(phase_opt.get('agc_fixed', args.get('agc_fixed', 1.0)))
        self.agc_min = float(phase_opt.get('agc_min', args.get('agc_min', 1.0)))
        self.agc_max = float(phase_opt.get('agc_max', args.get('agc_max', 8.0)))

        # Resolve data roots
        if self.phase == 'train':
            dir_data = phase_opt.get('dir_data', args['dir_data'])
        else:
            dir_data = phase_opt.get('dir_data', args['dir_data'])

        self.dir_roots = dir_data if isinstance(dir_data, list) else [dir_data]
        self.n_frames_video = []
        self.videos_gt = self._scan()
        self.num_video = len(self.videos_gt)
        self.num_frame = sum(n - self.n_seq + 1 for n in self.n_frames_video)
        print(f"Loading {phase} => {self.name} (VideoRAW): {self.num_video} videos, {self.num_frame} sequences")

    def _scan(self):
        videos_gt = []
        for root in self.dir_roots:
            if not os.path.isdir(root):
                continue
            # Subfolders each represent one video sequence
            subdirs = sorted(
                [d for d in glob.glob(os.path.join(root, '*')) if os.path.isdir(d)],
                key=natural_sort_key,
            )
            # Also support flat folder of .raw files if no subdirectories exist
            if not subdirs:
                subdirs = [root]

            for subdir in subdirs:
                raw_files = [
                    p for p in glob.glob(os.path.join(subdir, '*'))
                    if p.lower().endswith('.raw')
                ]
                raw_files.sort(key=natural_sort_key)
                if len(raw_files) >= self.n_seq:
                    videos_gt.append(raw_files)
                    self.n_frames_video.append(len(raw_files))
                elif len(raw_files) > 0:
                    print(f"[Warning] Skipping {subdir}: only {len(raw_files)} frames (< n_sequence={self.n_seq})")
        return videos_gt

    def _find_video_num(self, idx, n_poss_frames):
        for i, count in enumerate(n_poss_frames):
            if idx < count:
                return i, idx
            idx -= count
        return len(n_poss_frames) - 1, 0

    def _load_raw(self, path):
        img = np.fromfile(path, dtype=np.uint16)
        expected = self.raw_height * self.raw_width
        if img.size != expected:
            raise ValueError(
                f"RAW size mismatch for {path}: got {img.size} uint16 elements, "
                f"expected {expected} ({self.raw_height}x{self.raw_width})."
            )
        return img.reshape((self.raw_height, self.raw_width, 1)).astype(np.float32)

    def _sample_agc(self):
        if self.agc_mode == 'random':
            return float(np.random.uniform(self.agc_min, self.agc_max))
        elif self.agc_mode == 'fixed':
            return self.agc_fixed
        return 1.0

    def _add_noise(self, img_gt, agc):
        if self.values is not None and self.stds is not None:
            simulated_signal = img_gt / agc
            std_map = np.interp(simulated_signal, self.values, self.stds).astype(np.float32)
            final_std = std_map * agc * self.noise_coef
        else:
            final_std = self.default_noise_std * agc * self.noise_coef

        noise = np.random.normal(loc=0.0, scale=final_std, size=img_gt.shape).astype(np.float32)
        img_lq = np.clip(img_gt + noise, 0.0, self.max_val)
        return img_lq

    def _pack_bayer(self, img_np):
        # (H, W, 1) -> (1, H, W) -> pixel_unshuffle(2) -> (4, H/2, W/2)
        tensor = torch.from_numpy(np.ascontiguousarray(img_np)).permute(2, 0, 1)
        return F.pixel_unshuffle(tensor.unsqueeze(0), 2).squeeze(0)

    def __getitem__(self, idx):
        idx = idx % self.num_frame
        n_poss_frames = [n - self.n_seq + 1 for n in self.n_frames_video]
        video_idx, frame_idx = self._find_video_num(idx, n_poss_frames)
        f_gts = self.videos_gt[video_idx][frame_idx:frame_idx + self.n_seq]

        # Sample one AGC value per sequence
        agc = self._sample_agc()

        # Load frames, add independent per-frame noise, and normalize to [0, 1]
        gts_np = []
        lqs_np = []
        for path in f_gts:
            img_gt = self._load_raw(path)
            img_lq = self._add_noise(img_gt, agc)
            gts_np.append(img_gt / self.max_val)
            lqs_np.append(img_lq / self.max_val)

        # Sequence-consistent geometric augmentation & Bayer-phase-preserving crop
        if self.phase == 'train':
            flag_aug = random.randint(0, 7) if not self.no_augment else 0
            crop_size = self.patch_size * 2  # unpacked Bayer size
            # Ensure packed size is a multiple of size_must_mode
            packed_crop = (self.patch_size // self.size_must_mode) * self.size_must_mode
            crop_size = packed_crop * 2

            # Apply geometric augmentation to all frames with the same flag
            gts_aug = [data_augmentation(im, flag_aug) for im in gts_np]
            lqs_aug = [data_augmentation(im, flag_aug) for im in lqs_np]

            H_new, W_new, _ = gts_aug[0].shape

            # Determine top-left parity to preserve RGGB Bayer phase (assuming H, W are even)
            parity_y = flag_aug in [1, 2, 4, 7]
            parity_x = flag_aug in [4, 5, 6, 7]

            max_y = max(0, H_new - crop_size)
            max_x = max(0, W_new - crop_size)

            top = random.randint(0, max_y // 2) * 2
            top = top + 1 if parity_y and top + 1 <= max_y else top
            if parity_y and top % 2 == 0:
                top = max(0, top - 1)

            left = random.randint(0, max_x // 2) * 2
            left = left + 1 if parity_x and left + 1 <= max_x else left
            if parity_x and left % 2 == 0:
                left = max(0, left - 1)

            gts_np = [im[top:top + crop_size, left:left + crop_size, :] for im in gts_aug]
            lqs_np = [im[top:top + crop_size, left:left + crop_size, :] for im in lqs_aug]
        else:
            # Ensure packed dimensions are multiples of size_must_mode (unpacked: 2 * size_must_mode)
            align = self.size_must_mode * 2
            H_cur, W_cur, _ = gts_np[0].shape
            new_h = H_cur - (H_cur % align)
            new_w = W_cur - (W_cur % align)
            if new_h != H_cur or new_w != W_cur:
                gts_np = [im[:new_h, :new_w, :] for im in gts_np]
                lqs_np = [im[:new_h, :new_w, :] for im in lqs_np]

        gt_tensors = [self._pack_bayer(im) for im in gts_np]
        lq_tensors = [self._pack_bayer(im) for im in lqs_np]

        filenames = [
            os.path.split(os.path.dirname(p))[-1] + '.' + os.path.splitext(os.path.basename(p))[0]
            for p in f_gts
        ]
        filenames_prompts = list(f_gts)

        return torch.stack(lq_tensors), torch.stack(gt_tensors), filenames_prompts, filenames

    def __len__(self):
        return self.num_frame
