"""Feeder for the Navigator (SSNetNav) model. Clones
feeders/pku_feeder_importance_adaptive.py verbatim (the feeder behind
the strongest existing checkpoint, work_dir/pkummd/
MS_G3D_SSNet_Att_Dropout_Fast_Importance_W128, 76.14% top-1) and adds
one thing: a forward-looking fwd_distance label (distance from this
window's endpoint to the next action-label change, bounded by the
source video's end), the GT signal for the adaptive-stride Navigator
head. The proven importance-driven train-time window/stride sampling
(choose_window_size/choose_stride below) is left untouched -- it is
complementary to, not a replacement for, the learned inference-time
adaptive walk in main_ssnet_nav.py.
"""

import os
import pickle
import re
from collections import Counter

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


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
            items = [
                item.strip().rstrip(",")
                for item in line.split(",")
                if item.strip()
            ]
            current.extend(items)

    return set(train_ids), set(val_ids)


def parse_filename(filename):
    base = os.path.basename(filename)
    m = re.match(r"(\d+)-([A-Za-z])(?:\.txt)?$", base)
    if m:
        file_id_str, view_char = m.groups()
        return int(file_id_str), view_char.upper()

    base_no_ext = os.path.splitext(base)[0]
    m2 = re.match(r"(\d+)", base_no_ext)
    if m2:
        return int(m2.group(1)), "X"

    return 0, "X"


def get_rotation_matrix(yaw=0, pitch=0, roll=0):
    yaw = np.radians(yaw)
    pitch = np.radians(pitch)
    roll = np.radians(roll)

    r_yaw = np.array([
        [np.cos(yaw), 0, np.sin(yaw)],
        [0, 1, 0],
        [-np.sin(yaw), 0, np.cos(yaw)],
    ])
    r_pitch = np.array([
        [1, 0, 0],
        [0, np.cos(pitch), -np.sin(pitch)],
        [0, np.sin(pitch), np.cos(pitch)],
    ])
    r_roll = np.array([
        [np.cos(roll), -np.sin(roll), 0],
        [np.sin(roll), np.cos(roll), 0],
        [0, 0, 1],
    ])

    return r_yaw @ r_pitch @ r_roll


class Feeder(Dataset):
    def __init__(
        self,
        data_dir,
        label_dir,
        length_dir,
        split_path,
        window_size=255,
        stride=50,
        mode="train",
        yaw=0,
        pitch=0,
        roll=0,
        label_agg="last",
        bg_class=0,
        label_threshold=0.05,
        min_window_size=100,
        max_window_size=255,
        min_train_stride=50,
        max_train_stride=255,
        min_val_stride=2,
        max_val_stride=10,
        motion_weight=0.35,
        boundary_weight=0.65,
        boundary_context=8,
        smooth_kernel=5,
        peak_threshold=0.55,
        peak_prominence=0.08,
        peak_min_distance=8,
        peak_radius_train=2,
        peak_radius_val=3,
        peak_sampling_mode="replace_nearest",
        min_windows_per_video=1,
        return_fwd_distance=False,
        max_stride=None,
        debug=False,
        random_choose=False,
        random_shift=False,
        random_move=False,
        normalization=False,
        use_mmap=True,
        seed=None,
    ):
        assert mode in ["train", "val"], "mode must be 'train' or 'val'"
        assert label_agg in [
            "none",
            "mode",
            "majority",
            "center",
            "first",
            "last",
            "dominant_non_bg",
        ]

        self.data_dir = data_dir
        self.label_dir = label_dir
        self.length_dir = length_dir
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.mode = mode
        self.label_agg = "mode" if label_agg == "majority" else label_agg
        self.bg_class = int(bg_class)
        self.label_threshold = float(label_threshold)
        self.min_window_size = int(min_window_size)
        self.max_window_size = int(max_window_size)
        self.min_train_stride = int(min_train_stride)
        self.max_train_stride = int(max_train_stride)
        self.min_val_stride = int(min_val_stride)
        self.max_val_stride = int(max_val_stride)
        self.motion_weight = float(motion_weight)
        self.boundary_weight = float(boundary_weight)
        self.boundary_context = int(boundary_context)
        self.smooth_kernel = int(smooth_kernel)
        self.peak_threshold = float(peak_threshold)
        self.peak_prominence = float(peak_prominence)
        self.peak_min_distance = int(peak_min_distance)
        self.peak_radius_train = int(peak_radius_train)
        self.peak_radius_val = int(peak_radius_val)
        if peak_sampling_mode not in {"add", "replace_nearest"}:
            raise ValueError(
                "peak_sampling_mode must be 'add' or 'replace_nearest'."
            )
        self.peak_sampling_mode = peak_sampling_mode
        self.min_windows_per_video = int(min_windows_per_video)

        # Forward-looking label for the adaptive-stride Navigator
        # head: distance from this window's endpoint to the next
        # action-label change, bounded by the source video's end.
        # Off by default so this feeder can still be used as a
        # drop-in for non-Navigator models.
        self.return_fwd_distance = bool(return_fwd_distance)
        self.max_stride = int(max_stride) if max_stride is not None else self.window_size

        self.debug = bool(debug)
        self.seed = seed

        train_ids, val_ids = load_split_ids(split_path)
        self.allowed_ids = train_ids if mode == "train" else val_ids
        self.rotation_matrix = get_rotation_matrix(yaw=yaw, pitch=pitch, roll=roll)

        self.data = None
        self.label = None
        self.length = None
        self.video_infos = []
        self.windows = []
        self.window_labels = []
        self.window_to_video_idx = []
        self.sample_name = []

        self.load_data()

    def aggregate_window_label(self, label_window):
        if self.label_agg == "none":
            return label_window.astype(np.int64)
        if label_window.size == 0:
            return np.int64(self.bg_class)
        if self.label_agg == "first":
            return np.int64(label_window[0])
        if self.label_agg == "center":
            return np.int64(label_window[len(label_window) // 2])
        if self.label_agg == "last":
            return np.int64(label_window[-1])
        if self.label_agg == "mode":
            counts = np.bincount(label_window.astype(np.int64))
            return np.int64(np.argmax(counts))
        if self.label_agg == "dominant_non_bg":
            non_bg = label_window[label_window != self.bg_class]
            if non_bg.size == 0:
                return np.int64(self.bg_class)
            labels, counts = np.unique(non_bg.astype(np.int64), return_counts=True)
            ratios = counts / len(label_window)
            best_idx = np.argmax(ratios)
            if ratios[best_idx] >= self.label_threshold:
                return np.int64(labels[best_idx])
            return np.int64(self.bg_class)

        return label_window.astype(np.int64)

    @staticmethod
    def robust_normalize(score):
        score = np.asarray(score, dtype=np.float32)
        if score.size == 0:
            return score
        p5, p95 = np.percentile(score, [5, 95])
        denom = p95 - p5
        if denom <= 1e-6:
            return np.zeros_like(score, dtype=np.float32)
        return np.clip((score - p5) / denom, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def moving_average(score, kernel_size):
        score = np.asarray(score, dtype=np.float32)
        kernel_size = int(kernel_size)
        if kernel_size <= 1 or score.size < 3:
            return score
        if kernel_size % 2 == 0:
            kernel_size += 1
        pad = kernel_size // 2
        padded = np.pad(score, (pad, pad), mode="edge")
        kernel = np.ones(kernel_size, dtype=np.float32) / kernel_size
        return np.convolve(padded, kernel, mode="valid").astype(np.float32)

    def compute_scores_for_video(self, data_video):
        skeleton = data_video.reshape(-1, 2, 25, 3).astype(np.float32)
        num_frames = skeleton.shape[0]
        valid_person = np.any(skeleton != 0, axis=(2, 3))

        motion_person = np.zeros((num_frames, 2), dtype=np.float32)
        for t in range(1, num_frames):
            valid_pair = valid_person[t] & valid_person[t - 1]
            if not np.any(valid_pair):
                continue
            diff = skeleton[t] - skeleton[t - 1]
            dist = np.linalg.norm(diff, axis=-1).mean(axis=-1)
            motion_person[t, valid_pair] = dist[valid_pair]

        positive_motion = motion_person[motion_person > 0]
        if positive_motion.size:
            motion_person = np.clip(
                motion_person,
                0.0,
                np.percentile(positive_motion, 95),
            )

        valid_counts = valid_person.sum(axis=1)
        max_motion = motion_person.max(axis=1)
        mean_motion = np.divide(
            motion_person.sum(axis=1),
            np.maximum(valid_counts, 1),
            out=np.zeros(num_frames, dtype=np.float32),
            where=valid_counts > 0,
        )
        motion_score = 0.7 * max_motion + 0.3 * mean_motion

        velocity = np.zeros_like(skeleton)
        for t in range(1, num_frames):
            valid_pair = valid_person[t] & valid_person[t - 1]
            velocity[t, valid_pair] = skeleton[t, valid_pair] - skeleton[t - 1, valid_pair]

        feature = np.concatenate(
            [skeleton.reshape(num_frames, -1), velocity.reshape(num_frames, -1)],
            axis=1,
        )

        boundary_score = np.zeros(num_frames, dtype=np.float32)
        k = max(1, self.boundary_context)
        for t in range(num_frames):
            left = feature[max(0, t - k):t]
            right = feature[t + 1:min(num_frames, t + k + 1)]
            if left.size and right.size:
                boundary_score[t] = np.linalg.norm(left.mean(axis=0) - right.mean(axis=0))

        person_change = np.zeros(num_frames, dtype=np.float32)
        person_change[1:] = (valid_counts[1:] != valid_counts[:-1]).astype(np.float32)
        if np.any(person_change):
            boundary_score += person_change * max(np.percentile(boundary_score, 90), 1.0)

        motion_norm = self.moving_average(
            self.robust_normalize(motion_score),
            self.smooth_kernel,
        )
        boundary_norm = self.moving_average(
            self.robust_normalize(boundary_score),
            self.smooth_kernel,
        )
        importance = (
            self.motion_weight * motion_norm
            + self.boundary_weight * boundary_norm
        ).astype(np.float32)

        return motion_norm, boundary_norm, self.robust_normalize(importance)

    def choose_window_size(self, importance):
        importance = float(np.clip(importance, 0.0, 1.0))
        value = self.max_window_size - importance * (
            self.max_window_size - self.min_window_size
        )
        return int(np.clip(round(value), self.min_window_size, self.max_window_size))

    def choose_stride(self, importance):
        importance = float(np.clip(importance, 0.0, 1.0))
        if self.mode == "train":
            min_stride, max_stride = self.min_train_stride, self.max_train_stride
        else:
            min_stride, max_stride = self.min_val_stride, self.max_val_stride

        value = max_stride - importance * (max_stride - min_stride)
        return max(1, int(round(value)))

    def find_boundary_peaks(self, boundary_score):
        peaks = []
        last_peak = -self.peak_min_distance - 1

        for i in range(1, len(boundary_score) - 1):
            score = float(boundary_score[i])
            if score < self.peak_threshold:
                continue
            if score < boundary_score[i - 1] or score < boundary_score[i + 1]:
                continue

            left_base = float(np.min(boundary_score[max(0, i - self.peak_min_distance):i + 1]))
            right_base = float(np.min(boundary_score[i:min(len(boundary_score), i + self.peak_min_distance + 1)]))
            if score - max(left_base, right_base) < self.peak_prominence:
                continue

            if peaks and i - last_peak < self.peak_min_distance:
                if score > boundary_score[peaks[-1]]:
                    peaks[-1] = i
                    last_peak = i
                continue

            peaks.append(i)
            last_peak = i

        return peaks

    def add_window(self, video_idx, endpoint, adaptive_window_size, importance, source):
        info = self.video_infos[video_idx]
        local_num_frames = info["num_frames"]
        endpoint = int(np.clip(endpoint, 0, local_num_frames - 1))
        adaptive_window_size = int(np.clip(
            adaptive_window_size,
            1,
            min(self.window_size, local_num_frames),
        ))

        local_start = max(0, endpoint - adaptive_window_size + 1)
        local_end = endpoint + 1
        global_start = info["offset"] + local_start
        global_end = info["offset"] + local_end
        global_endpoint = info["offset"] + endpoint
        actual_len = local_end - local_start
        pad_left = self.window_size - actual_len

        meta = {
            "video_index": int(video_idx),
            "video_id": info["video_id"],
            "start": int(global_start),
            "end": int(global_end),
            "endpoint": int(global_endpoint),
            "local_start": int(local_start),
            "local_end": int(local_end),
            "local_endpoint": int(endpoint),
            "window_size": int(adaptive_window_size),
            "pad_left": int(pad_left),
            "importance": float(importance),
            "source": source,
        }

        label_window = self.label[global_start:global_end]
        self.windows.append(meta)
        self.window_to_video_idx.append(video_idx)
        self.window_labels.append(self.aggregate_window_label(label_window))
        self.sample_name.append(
            f"{info['video_id']}:{meta['local_start']}-{meta['local_end']}"
        )

    def build_windows_for_video(self, video_idx):
        if self.mode == "val":
            self.build_fixed_windows_for_video(video_idx)
            return

        info = self.video_infos[video_idx]
        data_video = self.data[info["offset"]:info["offset"] + info["num_frames"]]
        _, boundary_score, importance = self.compute_scores_for_video(data_video)

        endpoints = {}
        endpoint = 0
        while endpoint < info["num_frames"]:
            imp = float(importance[endpoint])
            endpoints[endpoint] = (
                self.choose_window_size(imp),
                imp,
                "adaptive_stride",
            )
            endpoint += self.choose_stride(imp)

        last_endpoint = info["num_frames"] - 1
        last_imp = float(importance[last_endpoint])
        endpoints[last_endpoint] = (
            self.choose_window_size(last_imp),
            last_imp,
            "video_end",
        )

        peaks = self.find_boundary_peaks(boundary_score)
        if self.peak_sampling_mode == "replace_nearest":
            for peak in peaks:
                replaceable = [
                    endpoint
                    for endpoint in endpoints
                    if endpoint != last_endpoint
                ]
                if not replaceable:
                    replaceable = list(endpoints)

                nearest = min(
                    replaceable,
                    key=lambda endpoint: abs(endpoint - peak),
                )
                endpoints.pop(nearest)

                imp = float(max(importance[peak], boundary_score[peak]))
                endpoints[peak] = (
                    self.choose_window_size(imp),
                    imp,
                    "boundary_peak",
                )
        else:
            peak_radius = (
                self.peak_radius_train
                if self.mode == "train"
                else self.peak_radius_val
            )
            for peak in peaks:
                for delta in range(-peak_radius, peak_radius + 1):
                    peak_endpoint = int(np.clip(
                        peak + delta,
                        0,
                        info["num_frames"] - 1,
                    ))
                    imp = float(max(
                        importance[peak_endpoint],
                        boundary_score[peak_endpoint],
                    ))
                    endpoints[peak_endpoint] = (
                        self.choose_window_size(imp),
                        imp,
                        "boundary_peak",
                    )

        if len(endpoints) < self.min_windows_per_video:
            fallback = np.linspace(
                0,
                info["num_frames"] - 1,
                num=self.min_windows_per_video,
                dtype=np.int64,
            )
            for ep in fallback:
                imp = float(importance[ep])
                endpoints[int(ep)] = (
                    self.choose_window_size(imp),
                    imp,
                    "min_coverage",
                )

        for ep in sorted(endpoints):
            win_size, imp, source = endpoints[ep]
            self.add_window(video_idx, ep, win_size, imp, source)

    def build_fixed_windows_for_video(self, video_idx):
        info = self.video_infos[video_idx]
        num_frames = info["num_frames"]
        stride = max(1, int(self.stride))

        if num_frames <= self.window_size:
            self.add_window(
                video_idx,
                endpoint=num_frames - 1,
                adaptive_window_size=self.window_size,
                importance=0.0,
                source="fixed_val_short_video",
            )
            return

        first_endpoint = self.window_size - 1
        for endpoint in range(first_endpoint, num_frames, stride):
            self.add_window(
                video_idx,
                endpoint=endpoint,
                adaptive_window_size=self.window_size,
                importance=0.0,
                source="fixed_val_stride",
            )

        if self.windows[-1]["video_index"] != video_idx or self.windows[-1]["local_endpoint"] != num_frames - 1:
            self.add_window(
                video_idx,
                endpoint=num_frames - 1,
                adaptive_window_size=self.window_size,
                importance=0.0,
                source="fixed_val_video_end",
            )

    def load_data(self):
        data_list = []
        label_list = []
        length_list = []

        file_list = sorted([
            f for f in os.listdir(self.data_dir)
            if f.endswith(".txt")
        ])

        offset = 0
        for fname in tqdm(file_list, desc=f"Loading {self.mode} samples"):
            video_name = fname.replace(".txt", "")
            file_id_num, _ = parse_filename(fname)

            allowed = False
            try:
                allowed = str(file_id_num) in self.allowed_ids or video_name in self.allowed_ids
            except Exception:
                allowed = video_name in self.allowed_ids
            if not allowed:
                continue

            data_path = os.path.join(self.data_dir, fname)
            label_path = os.path.join(self.label_dir, f"{video_name}.pkl")
            length_path = os.path.join(self.length_dir, f"{video_name}.pkl")

            data = np.loadtxt(data_path)
            with open(label_path, "rb") as f:
                sample_name, label = pickle.load(f, encoding="latin1")
            with open(length_path, "rb") as f:
                length = pickle.load(f, encoding="latin1")

            label = np.asarray(label, dtype=np.int64).reshape(-1)
            length = np.asarray(length, dtype=np.int64).reshape(-1)

            if data.shape[0] != label.shape[0]:
                raise ValueError(
                    f"Frame count mismatch for {fname}: "
                    f"data={data.shape[0]}, label={label.shape[0]}"
                )

            data_list.append(data)
            label_list.append(label)
            length_list.append(length)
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
        self.length = np.concatenate(length_list, axis=0)

        if self.debug:
            keep_frames = min(1000, len(self.data))
            self.data = self.data[:keep_frames]
            self.label = self.label[:keep_frames]
            self.length = self.length[:keep_frames]
            self.video_infos = [{
                "video_id": "debug",
                "offset": 0,
                "num_frames": keep_frames,
            }]

        self.windows = []
        self.window_labels = []
        self.window_to_video_idx = []
        self.sample_name = []

        for video_idx in range(len(self.video_infos)):
            self.build_windows_for_video(video_idx)

        if self.label_agg != "none":
            self.window_labels = np.asarray(self.window_labels, dtype=np.int64)
        else:
            self.window_labels = np.asarray(self.window_labels)
        self.window_to_video_idx = np.asarray(
            self.window_to_video_idx,
            dtype=np.int64,
        )

        for meta in self.windows:
            info = self.video_infos[meta["video_index"]]
            assert meta["start"] >= info["offset"]
            assert meta["end"] <= info["offset"] + info["num_frames"]
            assert meta["end"] == meta["endpoint"] + 1
            assert meta["pad_left"] >= 0

        if self.label_agg != "none":
            num_pos = int(np.sum(self.window_labels != self.bg_class))
            num_neg = int(np.sum(self.window_labels == self.bg_class))
            policy = (
                (
                    "adaptive importance "
                    f"peak_mode={self.peak_sampling_mode}"
                )
                if self.mode == "train"
                else f"fixed per-video stride={self.stride}"
            )
            source_counts = Counter(
                meta["source"] for meta in self.windows
            )
            print(
                f"[{self.mode}] {policy} windows={len(self.windows)} "
                f"positive={num_pos} negative={num_neg} "
                f"videos={len(self.video_infos)} "
                f"sources={dict(source_counts)}"
            )

    def __len__(self):
        return len(self.windows)

    def _fwd_distance_for(self, meta):
        info = self.video_infos[meta["video_index"]]
        video_end_exclusive = info["offset"] + info["num_frames"]
        end = meta["end"]
        last_class = self.label[end - 1]

        scan_limit = min(video_end_exclusive, end + self.max_stride)
        fwd_distance = 0
        i = end
        while i < scan_limit and self.label[i] == last_class:
            fwd_distance += 1
            i += 1
        return fwd_distance

    def __getitem__(self, idx):
        meta = self.windows[idx]
        start = meta["start"]
        end = meta["end"]

        data_window = self.data[start:end]
        label_window = self.label[start:end]
        total_len = int(self.length[end - 1])
        out_label = self.window_labels[idx]
        if self.label_agg != "none":
            out_label = int(out_label)

        last_class = label_window[-1]
        distance = 1
        for i in range(len(label_window) - 2, -1, -1):
            if label_window[i] == last_class:
                distance += 1
            else:
                break

        data_window = data_window.reshape(-1, 2, 25, 3)
        data_window = data_window @ self.rotation_matrix
        data_window = np.transpose(data_window, (3, 0, 2, 1))

        if data_window.shape[1] < self.window_size:
            padded = np.zeros(
                (data_window.shape[0], self.window_size,
                 data_window.shape[2], data_window.shape[3]),
                dtype=data_window.dtype,
            )
            pad_left = meta["pad_left"]
            padded[:, pad_left:pad_left + data_window.shape[1]] = data_window
            data_window = padded

        data_tensor = torch.from_numpy(
            np.ascontiguousarray(data_window.astype(np.float32))
        )

        if not self.return_fwd_distance:
            return (
                data_tensor,
                torch.tensor(out_label, dtype=torch.long),
                torch.tensor(int(distance), dtype=torch.long),
                torch.tensor(int(total_len), dtype=torch.long),
                torch.tensor(int(idx), dtype=torch.long),
                torch.tensor(int(meta["endpoint"]), dtype=torch.long),
            )

        fwd_distance = self._fwd_distance_for(meta)

        return (
            data_tensor,
            torch.tensor(out_label, dtype=torch.long),
            torch.tensor(int(distance), dtype=torch.long),
            torch.tensor(int(total_len), dtype=torch.long),
            torch.tensor(int(idx), dtype=torch.long),
            torch.tensor(int(meta["endpoint"]), dtype=torch.long),
            torch.tensor(int(fwd_distance), dtype=torch.long),
        )

    def top_k(self, score, top_k):
        rank = score.argsort()
        hit_top_k = [
            l in rank[i, -top_k:]
            for i, l in enumerate(self.window_labels)
        ]
        return sum(hit_top_k) * 1.0 / len(hit_top_k)
