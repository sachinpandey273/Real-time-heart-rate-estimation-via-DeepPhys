"""
Training dataset utilities for DeepPhys fine-tuning.

Expects preprocessed clip files (.npy) and corresponding bvp labels (.npy).
Each clip file shape: (T, H, W, 3)
Each bvp file shape: (T,)

This module exposes:
- UBFCClipDataset: PyTorch Dataset producing 6-channel inputs and scalar targets.
"""

import os
import glob
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms
import torch

# default image transform (resize handled at preprocessing; here we convert to float32 [0,1])
DEFAULT_TRANSFORMS = transforms.Compose([
    # expected inputs are numpy arrays; conversion done in __getitem__
])

def compute_target(bvp_segment):
    """
    Simple scalar target for a clip window: mean of BVP values.
    Replace with HR computation or other target as needed.
    """
    return float(np.mean(bvp_segment))


class UBFCClipDataset(Dataset):
    """
    Dataset that returns:
      - inp: torch.FloatTensor shape [6, H, W] (diff_3 + raw_3)
      - target: torch.FloatTensor shape [1]
    Parameters:
      - clips_dir: folder containing pairs of files: clip_*.npy and bvp_*.npy
      - window_len: temporal window length (number of frames) to use per sample
      - stride: stride between windows
      - transform: optional image transform applied to raw frame (per frame)
    """
    def __init__(self, clips_dir, window_len=2, stride=1, transform=None, normalize_diff=True):
        self.clips_dir = clips_dir
        self.clip_files = sorted(glob.glob(os.path.join(clips_dir, "clip_*.npy")))
        self.bvp_files = sorted(glob.glob(os.path.join(clips_dir, "bvp_*.npy")))
        if len(self.clip_files) == 0:
            raise FileNotFoundError(f"No clip_*.npy files found in {clips_dir}")
        if len(self.clip_files) != len(self.bvp_files):
            # allow matching by id if counts differ
            pass
        self.window_len = int(window_len)
        self.stride = int(stride)
        self.transform = transform
        self.normalize_diff = normalize_diff

        # build index: list of tuples (clip_path, bvp_path, start_idx)
        self.index = []
        for clip_path in self.clip_files:
            base = os.path.basename(clip_path)
            # assume matching bvp file: replace 'clip_' with 'bvp_'
            bvp_path = os.path.join(clips_dir, base.replace("clip_", "bvp_"))
            if not os.path.exists(bvp_path):
                # fallback: try to match by numeric id pattern
                # e.g., clip_subject1_000.npy -> bvp_subject1_000.npy
                # if not found, skip
                continue
            clip = np.load(clip_path, mmap_mode='r')
            T = clip.shape[0]
            # windows starting indices
            for s in range(0, max(1, T - self.window_len + 1), self.stride):
                self.index.append((clip_path, bvp_path, s))

        if len(self.index) == 0:
            raise ValueError("No windows generated — check window_len and clip durations.")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        clip_path, bvp_path, start = self.index[idx]
        clip = np.load(clip_path)  # (T, H, W, 3), uint8 or float
        bvp = np.load(bvp_path)    # (T,)

        # select temporal window
        end = start + self.window_len
        clip_seg = clip[start:end]  # (window_len, H, W, 3)
        bvp_seg = bvp[start:end]    # (window_len,)

        # We convert temporal window into a single training sample:
        # for DeepPhys (pair based), we can use last two frames in window if window_len==2.
        # More generally, we will compute diff = last_frame - prev_frame and raw = last_frame.
        if clip_seg.shape[0] < 2:
            # pad by repeating last frame (shouldn't happen if window_len>=2)
            last = clip_seg[-1]
            prev = clip_seg[-1]
        else:
            last = clip_seg[-1]
            prev = clip_seg[-2]

        # Ensure float32 in [0,1]
        last = last.astype(np.float32) / 255.0 if last.dtype != np.float32 else last
        prev = prev.astype(np.float32) / 255.0 if prev.dtype != np.float32 else prev

        # Apply optional per-frame transforms (torchvision transforms expect PIL or tensor; we keep numpy)
        # If user supplies a transform that accepts PIL, they can modify this code accordingly.

        # Compute diff and raw arrays with shape (3, H, W)
        # clip frames are (H,W,3) in RGB
        diff = last - prev  # values in [-1,1] roughly
        if self.normalize_diff:
            # simple scaling: keep diff as-is (both last and diff are [0,1]/[-1,1]). If you prefer normalization:
            # diff = diff / (np.mean(np.abs(diff)) + 1e-8)
            pass

        # transpose to channel-first
        diff = np.transpose(diff, (2, 0, 1)).astype(np.float32)
        raw = np.transpose(last, (2, 0, 1)).astype(np.float32)

        inp = np.concatenate([diff, raw], axis=0)  # (6, H, W)
        target = compute_target(bvp_seg)           # scalar

        # convert to torch tensors
        inp_t = torch.from_numpy(inp)
        tgt_t = torch.tensor([target], dtype=torch.float32)

        return inp_t, tgt_t
