import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

SKELETON_EDGES = [
    (0, 1), (1, 20), (20, 2), (2, 3),
    (20, 8), (8, 9), (9, 10), (10, 11), (11, 23), (10, 24),
    (20, 4), (4, 5), (5, 6), (6, 7), (7, 21), (6, 22),
    (0, 12), (12, 13), (13, 14), (14, 15),
    (0, 16), (16, 17), (17, 18), (18, 19),
]
def make_3d_anim(frames, edges, save_as="skeleton.gif", interval=50,
                 title=None, view=(18, -58),
                 person_colors=("blue", "red")):
    # frames shape: (T, 2, 25, 3)
    T, M, V, _ = frames.shape

    frames_nan = frames.copy()
    frames_nan[np.all(frames_nan == 0, axis=-1)] = np.nan

    fig = plt.figure(figsize=(6.4, 4.8))
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(top=0.86)

    if title:
        fig.text(
            0.08, 0.90,
            title,
            ha="left",
            va="center",
            fontsize=14,
            fontweight="bold"
        )

    frame_text = fig.text(
        0.5, 0.96,
        "",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.view_init(elev=view[0], azim=view[1])

    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-4.0, -1.5)
    ax.set_zlim(-1.0, 1.0)

    ax.set_xticks([1.0, 0.5, 0.0, -0.5, -1.0])
    ax.set_yticks([-4.0, -3.5, -3.0, -2.5, -2.0, -1.5])
    ax.set_zticks([-1.0, -0.5, 0.0, 0.5, 1.0])

    lines = []
    scatters = []

    for m in range(M):
        color = person_colors[m % len(person_colors)]

        scatter, = ax.plot([], [], [], "o", color=color, markersize=4)
        scatters.append(scatter)

        for start, end in edges:
            line, = ax.plot([], [], [], "-", color=color, lw=2)
            lines.append(line)

    def update(frame_idx):
        frame_text.set_text(f"Frame {frame_idx + 1}/{T}")

        line_idx = 0

        for m in range(M):
            xs_all = frames_nan[frame_idx, m, :, 0]
            ys_all = frames_nan[frame_idx, m, :, 1]
            zs_all = frames_nan[frame_idx, m, :, 2]

            scatters[m].set_data(xs_all, ys_all)
            scatters[m].set_3d_properties(zs_all)

            for start, end in edges:
                xs = [
                    frames_nan[frame_idx, m, start, 0],
                    frames_nan[frame_idx, m, end, 0],
                ]
                ys = [
                    frames_nan[frame_idx, m, start, 1],
                    frames_nan[frame_idx, m, end, 1],
                ]
                zs = [
                    frames_nan[frame_idx, m, start, 2],
                    frames_nan[frame_idx, m, end, 2],
                ]

                lines[line_idx].set_data(xs, ys)
                lines[line_idx].set_3d_properties(zs)
                line_idx += 1

        return lines + scatters + [frame_text]

    anim = FuncAnimation(fig, update, frames=T, interval=interval, blit=False)
    anim.save(save_as, writer="pillow", fps=1000 / interval, dpi=80)
    plt.close(fig)

def skeleton_txt_to_video(data_dir, video_id, save_as):
    txt_path = os.path.join(data_dir, f"{video_id}.txt")

    data = np.loadtxt(txt_path)          # (T, 150)
    frames = data.reshape(-1, 2, 25, 3)  # old coordinate order

    # Convert coordinate system:
    # old (x, y, z) -> new (x, z, y)
    # X-Y becomes ground plane, Z becomes vertical axis.
    frames = frames[..., [0, 2, 1]]
    frames[..., 1] *= -1

    make_3d_anim(
        frames,
        edges=SKELETON_EDGES,

        save_as=save_as,
        interval=50,
        title=f"PKU-MMD: {video_id}",
        view=(18, 58),
        person_colors=("blue", "red"),
    )

if __name__ == "__main__":
    DATA_DIR = "/home/user/Desktop/Test/Annisa/[CCU-COE]AnnisaUswaSufia/[CODE]MS-G3D-adaptive-window/data/pkummd/Data/PKU_Skeleton_Renew"

    skeleton_txt_to_video(
        data_dir=DATA_DIR,
        video_id="0008-L",
        save_as="0008-L_skeleton.gif",
    )