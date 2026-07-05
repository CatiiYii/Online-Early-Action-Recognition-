"""Feeder for the per-frame segmentation model (model.msg3d_ssnet_seg).

Unlike the windowed classify-last-frame feeders, every window here
carries a full per-frame label vector [W] (label_agg is implicitly
'none'), which the temporal smoothing loss needs. Windows are slid
WITHIN each video (never across the concatenation boundary between two
videos), so a window never mixes frames from two different recordings.
"""

import os
import pickle
import re

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

IGNORE_INDEX = -100


def load_split_ids(split_path):
    with open(split_path, "r") as f:
        lines = f.read().splitlines()

    train_ids, val_ids = [], []
    current = None
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if "Training" in line:
            current = train_ids
        elif "Validation" in line:
            current = val_ids
        elif current is not None:
            items = [it.strip().rstrip(",") for it in line.split(",") if it.strip()]
            current.extend(items)
    return set(train_ids), set(val_ids)


def parse_filename(filename):
    base = os.path.basename(filename)
    m = re.match(r"(\d+)-([A-Za-z])(?:\.txt)?$", base)
    if m:
        return int(m.group(1)), m.group(2).upper()
    base_no_ext = os.path.splitext(base)[0]
    m2 = re.match(r"(\d+)", base_no_ext)
    if m2:
        return int(m2.group(1)), "X"
    return 0, "X"


def get_rotation_matrix(yaw=0, pitch=0, roll=0):
    yaw, pitch, roll = np.radians(yaw), np.radians(pitch), np.radians(roll)
    r_yaw = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    r_pitch = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    r_roll = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
    return r_yaw @ r_pitch @ r_roll


class Feeder(Dataset):
    def __init__(self, data_dir, label_dir, length_dir, split_path,
                 window_size=128, stride=64, mode='train',
                 yaw=0, pitch=0, roll=0,
                 debug=False, normalization=False, use_mmap=True,
                 random_choose=False, random_shift=False, random_move=False,
                 seed=None, label_agg='none', **kwargs):
        assert mode in ['train', 'val'], "mode must be 'train' or 'val'"
        self.data_dir = data_dir
        self.label_dir = label_dir
        self.length_dir = length_dir
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.mode = mode
        self.debug = bool(debug)
        self.rotation_matrix = get_rotation_matrix(yaw=yaw, pitch=pitch, roll=roll)

        train_ids, val_ids = load_split_ids(split_path)
        self.allowed_ids = train_ids if mode == 'train' else val_ids

        self.data = None
        self.label = None
        self.video_infos = []
        self.windows = []          # list of global start indices (full windows)
        self.sample_name = []
        self.load_data()

    def load_data(self):
        data_list, label_list = [], []
        file_list = sorted([f for f in os.listdir(self.data_dir) if f.endswith('.txt')])

        offset = 0
        for fname in tqdm(file_list, desc=f"Loading {self.mode} samples (seg)"):
            video_name = fname.replace('.txt', '')
            file_id_num, _ = parse_filename(fname)
            allowed = False
            try:
                allowed = str(file_id_num) in self.allowed_ids or video_name in self.allowed_ids
            except Exception:
                allowed = video_name in self.allowed_ids
            if not allowed:
                continue

            data = np.loadtxt(os.path.join(self.data_dir, fname))
            with open(os.path.join(self.label_dir, f"{video_name}.pkl"), 'rb') as f:
                _, label = pickle.load(f, encoding='latin1')
            label = np.asarray(label, dtype=np.int64).reshape(-1)
            if data.shape[0] != label.shape[0]:
                raise ValueError(
                    f"Frame count mismatch for {fname}: data={data.shape[0]}, label={label.shape[0]}")

            data_list.append(data)
            label_list.append(label)
            self.video_infos.append({
                "video_id": video_name,
                "offset": offset,
                "num_frames": data.shape[0],
            })
            offset += data.shape[0]

        if not data_list:
            raise RuntimeError("No files loaded. Check paths and split ids.")

        self.data = np.concatenate(data_list, axis=0)
        self.label = np.concatenate(label_list, axis=0)

        if self.debug:
            keep = min(2000, len(self.data))
            self.data = self.data[:keep]
            self.label = self.label[:keep]
            self.video_infos = [{"video_id": "debug", "offset": 0, "num_frames": keep}]

        W = self.window_size
        skipped = 0
        for info in self.video_infos:
            start = info["offset"]
            n = info["num_frames"]
            if n < W:
                skipped += 1
                continue
            # full-size windows within this video; last one back-aligned
            local_starts = list(range(0, n - W + 1, self.stride))
            if local_starts[-1] != n - W:
                local_starts.append(n - W)
            for ls in local_starts:
                self.windows.append(start + ls)

        self.sample_name = [str(g) for g in self.windows]
        print(f"[seg-{self.mode}] videos={len(self.video_infos)} "
              f"windows={len(self.windows)} (skipped {skipped} videos shorter than W={W})")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        g_start = self.windows[idx]
        W = self.window_size
        data_window = self.data[g_start:g_start + W]            # (W, 150)
        label_window = self.label[g_start:g_start + W].astype(np.int64)  # (W,)

        data_window = data_window.reshape(-1, 2, 25, 3)         # (W, 2, 25, 3)
        data_window = data_window @ self.rotation_matrix
        data_window = np.transpose(data_window, (3, 0, 2, 1))   # (3, W, 25, 2)

        return (
            np.ascontiguousarray(data_window.astype(np.float32)),
            label_window,
            idx,
        )
