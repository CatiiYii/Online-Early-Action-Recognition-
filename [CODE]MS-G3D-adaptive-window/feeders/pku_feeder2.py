import torch
import os
import numpy as np
from torch.utils.data import Dataset, DataLoader
import pickle
from tqdm import tqdm
import re
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d import Axes3D
import argparse

SKELETON_EDGES = [
    # head/neck/spine/shoulder-right/arm-right chain (example)
    (0, 1), (1, 20), (20, 2), (2, 3),
    (20, 8), (8, 9), (9, 10), (10, 11), (11, 23), (10,
                                                   24),            # spine to left arm chain
    # spine to hips/legs etc.
    (20, 4), (4, 5), (5, 6), (6, 7), (7, 21), (6, 22),
    (0, 12), (12, 13), (13, 14), (14, 15),        # spine to right arm chain
    (0, 16), (16, 17), (17, 18), (18, 19),
]


def load_split_ids(split_path):
    with open(split_path, 'r') as f:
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
            # Remove trailing commas, split on ','
            items = [item.strip().rstrip(',')
                     for item in line.split(',') if item.strip()]
            current.extend(items)

    return set(train_ids), set(val_ids)


def _angle_deg(v, name):
    """Coerce a config angle to float degrees, tolerating None / "" and
    typo'd strings like '0s' (a stray suffix). Falls back to the leading
    numeric token, else 0, with a warning -- never crashes the data load."""
    if v is None or v == "":
        return 0.0
    try:
        return float(v)
    except (TypeError, ValueError):
        m = re.match(r"\s*(-?\d+(?:\.\d+)?)", str(v))
        val = float(m.group(1)) if m else 0.0
        print(f"[pku_feeder2] WARNING: non-numeric {name}={v!r}; using {val}. "
              f"Fix this in your config.")
        return val


def get_rotation_matrix(yaw=0, pitch=0, roll=0):
    # Robust to config values that arrive as None / "" / typo'd strings
    # (e.g. an empty YAML key `yaw:` -> None, or `yaw: 0s` -> '0s').
    yaw = np.radians(_angle_deg(yaw, "yaw"))
    pitch = np.radians(_angle_deg(pitch, "pitch"))
    roll = np.radians(_angle_deg(roll, "roll"))

    R_yaw = np.array([
        [np.cos(yaw), 0, np.sin(yaw)],
        [0, 1, 0],
        [-np.sin(yaw), 0, np.cos(yaw)]
    ])

    R_pitch = np.array([
        [1, 0, 0],
        [0, np.cos(pitch), -np.sin(pitch)],
        [0, np.sin(pitch), np.cos(pitch)]
    ])

    R_roll = np.array([
        [np.cos(roll), -np.sin(roll), 0],
        [np.sin(roll), np.cos(roll), 0],
        [0, 0, 1]
    ])

    return R_yaw @ R_pitch @ R_roll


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


class Feeder(Dataset):
    def __init__(self, data_dir, label_dir, length_dir, split_path,
                 window_size=255, stride=50, mode='train',
                 yaw=0, pitch=0, roll=0,
                 label_agg='last',
                 return_fwd_distance=False, max_stride=None,
                 seed=None, random_choose=False, random_shift=False, random_move=False,
                 normalization=False, debug=False, use_mmap=True):

        self.debug = debug

        assert mode in ['train', 'val'], "Mode must be 'train' or 'val'"

        assert label_agg in ('none', 'mode', 'majority', 'center', 'first', 'last')
        self.label_agg = 'mode' if label_agg == 'majority' else label_agg

        self.data_dir = data_dir
        self.label_dir = label_dir
        self.length_dir = length_dir
        self.window_size = window_size
        # self.stride = stride if mode == 'train' else 1
        self.stride = stride
        self.mode = mode

        # Forward-looking label for the adaptive-stride Navigator
        # head: distance from the end of this window to the next
        # action-label change, capped at max_stride. Off by default
        # so existing feeders/configs are unaffected.
        self.return_fwd_distance = return_fwd_distance
        self.max_stride = max_stride if max_stride is not None else window_size

        train_ids, val_ids = load_split_ids(split_path)
        self.allowed_ids = train_ids if mode == 'train' else val_ids

        self.data = None
        self.label = None
        self.windows = []
        self.rotation_matrix = get_rotation_matrix(
            yaw=yaw, pitch=pitch, roll=roll)

        self.load_data()

    def load_data(self):
        # print("Loading data from:", self.data_dir)
        # print("Loading labels from:", self.label_dir)
        # print("Loading lengths from:", self.length_dir)

        data_list = []
        label_list = []
        length_list = []
        file_frame_counts = [] 

        # list and sort data files
        file_list = sorted([f for f in os.listdir(
            self.data_dir) if f.endswith('.txt')])

        for fname in tqdm(file_list, desc=f"Loading {self.mode} samples"):
            video_name = fname.replace('.txt', '')
            file_id_num, view_char = parse_filename(fname)

            allowed = False
            if self.allowed_ids is None:
                allowed = True
            else:
                try:
                    if (int(file_id_num) in self.allowed_ids) or (video_name in self.allowed_ids):
                        allowed = True
                except Exception:
                    if video_name in self.allowed_ids:
                        allowed = True

            if not allowed:
                continue

            data_path = os.path.join(self.data_dir, fname)
            label_path = os.path.join(self.label_dir, f"{video_name}.pkl")
            length_path = os.path.join(self.length_dir, f"{video_name}.pkl")

            # load data
            data = np.loadtxt(data_path)  # shape (Ti, 150)

            # load labels: support both new tuple format and old plain array
            try:
                with open(label_path) as f:
                    self.sample_name, label = pickle.load(f)
            except:
                # for pickle file from python2
                with open(label_path, 'rb') as f:
                    self.sample_name, label = pickle.load(
                        f, encoding='latin1')
                    
            try:
                with open(length_path) as f:
                    length = pickle.load(f)
            except:
                with open(length_path, 'rb') as f:
                    length = pickle.load(f, encoding='latin1')

            label = np.asarray(label, dtype=np.int64).reshape(-1)

            if data.shape[0] != label.shape[0]:
                raise ValueError(
                    f"Frame count mismatch for {fname}: data frames = {data.shape[0]}, label frames = {self.label.shape[0]}"
                )

            data_list.append(data)           # append (Ti, 150)
            label_list.append(label)     # append (Ti,)
            length_list.append(length)  # append (Ti,)
            file_frame_counts.append(data.shape[0])  # scalar Ti

        if len(data_list) == 0:
            raise RuntimeError(
                "No files loaded — check data_dir, label_dir and split ids.")

        # concatenate all sequences (time-concatenation)
        self.data = np.concatenate(data_list, axis=0)      # shape [T_total, 150]
        self.label = np.concatenate(label_list, axis=0)  # shape [T_total,]
        self.length = np.concatenate(length_list, axis=0)  # shape [T_total,]
        self.file_frame_counts = np.array(file_frame_counts, dtype=np.int64)  # per-file counts

        if self.debug:
            self.label = self.label[0:1000]
            self.data = self.data[0:1000]
            self.sample_name = self.sample_name[0:1000]
            self.length = self.length[0:1000]


        #sliding window
        total_frames = len(self.data)
        self.windows = [
            start for start in range(0, total_frames - self.window_size + 1, self.stride)
        ]

        cum_frames = np.cumsum(self.file_frame_counts)
        self.cum_frames = cum_frames
        self.window_to_video_idx = []
        for start in self.windows:
            vid_idx = int(np.searchsorted(cum_frames, start, side='right'))
            self.window_to_video_idx.append(vid_idx)
        self.window_to_video_idx = np.array(self.window_to_video_idx, dtype=np.int64)


        # print(f"Total concatenated frames: {total_frames}")
        # print(f"Total windows: {len(self.windows)}")

        self.window_labels = []
        for start in self.windows:
            label_window = self.label[start:start + self.window_size]
            if self.label_agg == 'none':
                out_label = label_window.astype(np.int64)
            elif self.label_agg == 'first':
                out_label = np.int64(label_window[0])
            elif self.label_agg == 'center':
                out_label = np.int64(label_window[len(label_window) // 2])
            elif self.label_agg == 'last':
                out_label = np.int64(label_window[-1])
            elif self.label_agg == 'mode':
                if label_window.size == 0:
                    out_label = np.int64(0)
                else:
                    counts = np.bincount(label_window.astype(np.int64))
                    out_label = np.int64(np.argmax(counts))
            else:
                out_label = label_window.astype(np.int64)

            self.window_labels.append(out_label)

        self.window_labels = np.array(self.window_labels)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        start = self.windows[idx]
        end = start + self.window_size

        data_window = self.data[start:end]      # (window_size, 150)
        label_window = self.label[start:end]   # (window_size,)
        #total_len = self.length[idx + self.window_size - 1] 
        #  # (window_size,)
        total_len = self.length[start + self.window_size - 1]

        out_label = self.window_labels[idx]

        last_class = label_window[-1]
        distance = 1
        for i in range(len(label_window) - 2, -1, -1):
            if label_window[i] == last_class:
                distance += 1
            else:
                break

        # Reshape: (T, 150) → (T, 25, 3, 2)
        data_window = data_window.reshape(-1, 2, 25, 3)  # (T, 2, 25, 3)
        data_window = data_window @ self.rotation_matrix
        # data_window = data_window.reshape(self.window_size, 150)
        data_window = np.transpose(data_window, (3, 0, 2, 1))  # (3, T, 25, 2)

        if not self.return_fwd_distance:
            return data_window.astype(np.float32), out_label, distance, total_len, idx

        # Forward distance: how many frames past the end of this
        # window still belong to the same action, bounded by the
        # source video's end so the scan never crosses into the
        # next concatenated video. This is the GT signal for the
        # adaptive-stride Navigator head.
        video_idx = int(self.window_to_video_idx[idx])
        video_end_exclusive = int(self.cum_frames[video_idx])
        scan_limit = min(video_end_exclusive, end + self.max_stride)

        fwd_distance = 0
        i = end
        while i < scan_limit and self.label[i] == last_class:
            fwd_distance += 1
            i += 1

        return (
            data_window.astype(np.float32),
            out_label,
            distance,
            total_len,
            idx,
            fwd_distance,
        )

    def top_k(self, score, top_k):
        rank = score.argsort()
        hit_top_k = [l in rank[i, -top_k:]
                     for i, l in enumerate(self.window_labels)]
        return sum(hit_top_k) * 1.0 / len(hit_top_k)

# def make_3d_anim(frames, edges, save_as='anim.gif', interval=50):
#     """
#     frames: np.array of shape (T, M, V, 3)
#     edges: list of tuples (start_joint, end_joint)
#     save_as: filename to save animation
#     interval: time between frames in ms
#     """

#     T, M, V, _ = frames.shape

#     # Replace all-zero joints with np.nan to avoid plotting errors
#     frames_nan = frames.copy()
#     zero_mask = np.all(frames_nan == 0, axis=-1)  # shape: (T, M, V)
#     frames_nan[zero_mask] = np.nan

#     fig = plt.figure()
#     ax = fig.add_subplot(111, projection='3d')

#     # Set axis limits based on the data
#     all_coords = frames_nan.reshape(-1, 3)
#     ax.set_xlim(np.nanmin(all_coords[:, 0]), np.nanmax(all_coords[:, 0]))
#     ax.set_ylim(np.nanmin(all_coords[:, 1]), np.nanmax(all_coords[:, 1]))
#     ax.set_zlim(np.nanmin(all_coords[:, 2]), np.nanmax(all_coords[:, 2]))

#     # Initialize Line3D objects for each edge
#     lines = []
#     for m in range(M):
#         for start, end in edges:
#             line, = ax.plot([0, 0], [0, 0], [0, 0], 'o-', lw=2)
#             lines.append(line)

#     def update(frame_idx):
#         line_idx = 0
#         for m in range(M):
#             for start, end in edges:
#                 xs = [frames_nan[frame_idx, m, start, 0],
#                       frames_nan[frame_idx, m, end, 0]]
#                 ys = [frames_nan[frame_idx, m, start, 1],
#                       frames_nan[frame_idx, m, end, 1]]
#                 zs = [frames_nan[frame_idx, m, start, 2],
#                       frames_nan[frame_idx, m, end, 2]]

#                 lines[line_idx].set_data(xs, ys)
#                 lines[line_idx].set_3d_properties(zs)
#                 line_idx += 1
#         return lines

#     anim = FuncAnimation(fig, update, frames=T, interval=interval, blit=False)
#     anim.save(save_as, writer='pillow', fps=1000/interval, dpi=80)
#     plt.close(fig)
#     # print(f"Animation saved to {save_as}")
def make_3d_anim(frames, edges, save_as='anim.gif', interval=50,
                 title=None, view=(18, -58),
                 person_colors=('red', 'blue')):
    """
    frames: np.array of shape (T, M, V, 3)
    edges: list of tuples (start_joint, end_joint)
    save_as: filename to save animation
    interval: time between frames in ms
    title: optional title, e.g. "PKU-MMD: 0006-L"
    """

    T, M, V, _ = frames.shape

    # Replace all-zero joints with np.nan to avoid plotting errors
    frames_nan = frames.copy()
    zero_mask = np.all(frames_nan == 0, axis=-1)  # shape: (T, M, V)
    frames_nan[zero_mask] = np.nan

    fig = plt.figure(figsize=(6.4, 4.8))
    ax = fig.add_subplot(111, projection='3d')

    if title:
        ax.set_title(title, loc='left', fontsize=14, fontweight='bold', pad=10)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.view_init(elev=view[0], azim=view[1])

    # Set equal-ish axis limits so the skeleton is not stretched diagonally
    all_coords = frames_nan.reshape(-1, 3)
    mins = np.nanmin(all_coords, axis=0)
    maxs = np.nanmax(all_coords, axis=0)
    center = (mins + maxs) / 2
    radius = np.nanmax(maxs - mins) / 2 + 0.35

    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)

    # One fixed color per person: person 0 = red, person 1 = blue
    lines = []
    scatters = []

    for m in range(M):
        color = person_colors[m % len(person_colors)]

        scatter, = ax.plot([], [], [], 'o', color=color, markersize=4)
        scatters.append(scatter)

        for start, end in edges:
            line, = ax.plot([], [], [], '-', color=color, lw=2)
            lines.append(line)

    def update(frame_idx):
        line_idx = 0

        for m in range(M):
            xs_all = frames_nan[frame_idx, m, :, 0]
            ys_all = frames_nan[frame_idx, m, :, 1]
            zs_all = frames_nan[frame_idx, m, :, 2]

            scatters[m].set_data(xs_all, ys_all)
            scatters[m].set_3d_properties(zs_all)

            for start, end in edges:
                xs = [frames_nan[frame_idx, m, start, 0],
                      frames_nan[frame_idx, m, end, 0]]
                ys = [frames_nan[frame_idx, m, start, 1],
                      frames_nan[frame_idx, m, end, 1]]
                zs = [frames_nan[frame_idx, m, start, 2],
                      frames_nan[frame_idx, m, end, 2]]

                lines[line_idx].set_data(xs, ys)
                lines[line_idx].set_3d_properties(zs)
                line_idx += 1

        return lines + scatters

    anim = FuncAnimation(fig, update, frames=T, interval=interval, blit=False)
    anim.save(save_as, writer='pillow', fps=1000 / interval, dpi=80)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--save', type=str, default=None,
                        help='save animation to file (mp4 or gif)')
    parser.add_argument('--interval', type=int, default=40,
                        help='ms between frames')
    args = parser.parse_args()

    DATA_DIR = "/home/user/Annisa/MS-G3D/data/pkummd/Data/PKU_Skeleton_Renew"
    LABEL_DIR = "/home/user/Annisa/MS-G3D/data/pkummd/Label"
    SPLIT_PATH = "/home/user/Annisa/MS-G3D/data/pkummd/Split/cross-subject.txt"
    LENGTH_DIR= "/home/user/Annisa/MS-G3D/data/pkummd/Length"

    train_dataset = Feeder(
        data_dir=DATA_DIR,
        label_dir=LABEL_DIR,
        split_path=SPLIT_PATH,
        length_dir=LENGTH_DIR,
        window_size=300,
        stride=5,
        mode='train',
        # yaw=90,
        pitch=-90
    )

    val_dataset = Feeder(
        data_dir=DATA_DIR,
        label_dir=LABEL_DIR,
        split_path=SPLIT_PATH,
        length_dir=LENGTH_DIR,
        window_size=300,
        stride=1,
        mode='val'
    )

    # def my_collate(batch):
    #     data = torch.tensor([b[0] for b in batch], dtype=torch.float32)
    #     label = torch.tensor([b[1] for b in batch], dtype=torch.long)
    #     distance = torch.tensor([b[2] for b in batch],
    #                             dtype=torch.long)  # convert int to tensor
    #     idx = torch.tensor([b[3] for b in batch], dtype=torch.long)
    #     return data, label, distance, idx

    train_loader = DataLoader(
        train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32,
                            shuffle=False)

    print("\n--- Testing Train Loader ---")
    for i, (data, label, distance, total_len, idx) in enumerate(train_loader):
        # print(f"Batch {i} | Data: {data.shape} | Label: {label.shape} | Distance: {distance.shape} | Len: {total_len.shape}")
        # print(data.shape, label, distance, total_len, idx)
        # if i == 1:
        #     break
        pass


    # print("\n--- Testing Val Loader ---")
    # for i, (data, label, distance, total_len, idx) in enumerate(val_loader):
    #     # print(f"Sample {i} | Data: {data.shape} | Label: {label.shape} | Distance: {distance.shape} | Len: {total_len.shape}")
    #     print(data.shape, label, distance, total_len, idx)
    #     if i == 5:
    #         break

    # testing data visualization

    # print('example one train_dataset: ', len(train_dataset))
    # sample_data, sample_label, distance, total_len, idx = train_dataset[1002]
    # print('sample_data before anim:', sample_data.shape)
    # print('sample_label before anim:', sample_label.shape)
    # print(sample_label)
    # print('distance: ', distance)
    # print('len: ', total_len)

    # edges = SKELETON_EDGES
    # frames = sample_data.reshape(-1, 2, 25, 3)
    # make_3d_anim(frames, edges=edges, save_as=args.save, interval=args.interval)


if __name__ == "__main__":
    main()
