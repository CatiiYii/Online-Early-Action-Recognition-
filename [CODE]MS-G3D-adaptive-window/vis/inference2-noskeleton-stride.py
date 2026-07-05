#!/usr/bin/env python3
"""
realtime_save_and_show_no_skeleton.py

Show video with action prediction overlay (no skeleton drawing) and save the video simultaneously.

Usage:
  python realtime_save_and_show_no_skeleton.py --video input.mp4 --skel skeleton.txt --model_ckpt model.pth --out out_prediction.mp4

Controls while running:
  - 'q' : quit (will save file and close)
  - 'p' : pause / resume display
"""

import argparse
import time
import math
from collections import deque
from statistics import mean

import cv2
import numpy as np
import torch

# ---------------------------
# Replace with your actual model load logic
# ---------------------------
def load_model_placeholder(checkpoint_path, device='cuda'):
    from model.msg3d2 import Model
    model = Model(num_class=52, num_point=25, num_person=2, graph='graph.ntu_rgb_d.AdjMatrixGraph', num_g3d_scales=6, num_gcn_scales=13).to(device)
    ck = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ck['model_state_dict'])
    model.eval()
    return model

# ---------------------------
# Helper functions (keeping only what's needed for prediction)
# ---------------------------
def parse_skel_line(line, expected=150):
    vals = [float(x) for x in line.strip().split()]
    if len(vals) < expected:
        vals += [0.0] * (expected - len(vals))
    arr = np.array(vals[:expected], dtype=np.float32)
    p0 = arr[0:75].reshape(25,3)
    p1 = arr[75:150].reshape(25,3)
    return np.stack([p0, p1], axis=0)

def get_rotation_matrix(yaw=0, pitch=0, roll=0):
    ry = math.radians(yaw); rp = math.radians(pitch); rr = math.radians(roll)
    Rx = np.array([[1,0,0],[0,math.cos(rr),-math.sin(rr)],[0,math.sin(rr),math.cos(rr)]], dtype=np.float32)
    Ry = np.array([[math.cos(rp),0,math.sin(rp)],[0,1,0],[-math.sin(rp),0,math.cos(rp)]], dtype=np.float32)
    Rz = np.array([[math.cos(ry), -math.sin(ry),0],[math.sin(ry), math.cos(ry),0],[0,0,1]], dtype=np.float32)
    return Rz @ Ry @ Rx

def preprocess_window_np(window_np, rotation_matrix):
    """
    window_np: (T,150)
    returns torch tensor (1,3,T,25,2) dtype=float32
    """
    T = window_np.shape[0]
    data_window = window_np.reshape(T, 2, 25, 3)           # (T,2,25,3)
    flat = data_window.reshape(-1, 3) @ rotation_matrix.T  # rotate coords
    data_window = flat.reshape(T, 2, 25, 3)
    data_window = np.transpose(data_window, (3, 0, 2, 1)).astype(np.float32)  # (3,T,25,2)
    data_tensor = torch.from_numpy(data_window).unsqueeze(0)  # (1,3,T,25,2)
    return data_tensor

def draw_prediction_overlay(frame, predicted_label, predicted_prob, frame_idx, elapsed, overall_fps=0):
    """Draw prediction information on frame without skeleton."""
    h, w = frame.shape[:2]
    
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 90), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    cv2.putText(frame, f"FPS: {overall_fps:.1f}", (w - 120, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    
    cv2.putText(frame, f"Frame: {frame_idx} / Time: {elapsed:.1f}s", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 2, cv2.LINE_AA)
    
    if predicted_label is not None:
        if args.class_names:
            class_name = args.class_names[predicted_label]
            cv2.putText(frame, f"PREDICTION: {predicted_label} - {class_name} ({predicted_prob:.2%})", 
                   (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 
                   (255, 255, 255), 2, cv2.LINE_AA)
        else:
            cv2.putText(frame, f"PREDICTION: {predicted_label} ({predicted_prob:.2%})", 
                   (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 
                   (255, 255, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "PREDICTION: --", (10, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    
    return frame

# ---------------------------
# Main realtime function
# ---------------------------
def realtime_save_show_no_skeleton(args):
    device = "cuda" if torch.cuda.is_available() and args.device == 'cuda' else "cpu"

    # load model
    print("Loading model checkpoint:", args.model_ckpt)
    model = load_model_placeholder(args.model_ckpt, device=device)

    perf_metrics = {
        'frame_times': deque(maxlen=60),  # Store last 60 frames for smooth FPS
        'inference_times': deque(maxlen=60),
        'overall_fps': 0,
        'model_fps': 0,
        'avg_inference_time': 0
    }

    rot = get_rotation_matrix(args.yaw, args.pitch, args.roll).astype(np.float32)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError("Cannot open video: " + args.video)

    img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    print(f"Video: {img_w}x{img_h} @ {fps:.1f} FPS")

    # open skeleton txt
    with open(args.skel, 'r') as f:
        sk_lines = [ln.strip() for ln in f if ln.strip()]

    sk_iter = iter(sk_lines)

    window = deque(maxlen=args.window)
    st_prev = None
    smoothing_q = deque(maxlen=args.smoothing)
    last_emitted = None
    same_count = 0

    # prepare writer
    writer = None
    if args.out:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.out, fourcc, fps, (img_w, img_h))
        if not writer.isOpened():
            print("Warning: VideoWriter could not be opened. Output will not be saved.")
            writer = None
        else:
            print("Saving to:", args.out)

    paused = False
    frame_idx = 0
    start_time = time.time()
    last_fps_update = time.time()
    frame_count = 0
    inference_count = 0

    # CHANGED: keep last displayed prediction between stride runs
    last_display_label = None  # CHANGED
    last_display_prob = 0.0    # CHANGED

    while True:
        frame_start = time.time()

        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("Video finished or cannot read frame.")
                break

            # get skeleton line
            try:
                line = next(sk_iter)
                sk_frame = parse_skel_line(line)
            except StopIteration:
                # no more skeleton frames -> reuse last or use zeros
                sk_frame = window[-1].reshape(2,25,3) if len(window)>0 else np.zeros((2,25,3), dtype=np.float32)

            # rotate and optionally center root
            flat = sk_frame.reshape(-1,3) @ rot.T
            sk_frame = flat.reshape(2,25,3)
            if args.center_root:
                root = sk_frame[args.person, 0]
                if not np.allclose(root, 0.0):
                    sk_frame = sk_frame - root

            # push into window as flattened 150 array
            window.append(sk_frame.reshape(-1))

            predicted_label = None
            predicted_prob = 0.0

            # CHANGED: run_inference already present, keep it
            run_inference = (len(window) == args.window) and (args.stride > 0) and (frame_idx % args.stride == 0)

            if run_inference:
            # if len(window) == args.window:
                inference_start = time.perf_counter()  
                # prepare model input
                with torch.no_grad():
                    data_tensor = preprocess_window_np(np.stack(list(window), axis=0), rot).to(device)
                    if st_prev is not None:
                        st_prev_input = (st_prev / args.max_distance).to(device)
                    else:
                        st_prev_input = torch.ones((1,1), device=device)

                    output, s_pred = model(data_tensor, st_prev_input)

                    # get prediction scores
                    scores = output
                    if isinstance(scores, torch.Tensor) and scores.dim() == 3:
                        scores = scores[:, -1, :]
                    probs = torch.softmax(scores, dim=-1).cpu().numpy()[0]

                    # update st_prev
                    try:
                        st_np = s_pred.detach().cpu().numpy()
                        st_prev = torch.from_numpy(st_np).to(device) * args.max_distance + 1.0
                    except Exception:
                        try:
                            sval = float(s_pred.detach().cpu().item())
                            st_prev = torch.tensor([[sval * args.max_distance + 1.0]], device=device)
                        except:
                            pass

                    # smoothing/debounce
                    smoothing_q.append(probs)
                    avg = np.mean(np.stack(list(smoothing_q), axis=0), axis=0) if len(smoothing_q)>0 else probs
                    top_idx = int(np.argmax(avg))
                    top_prob = float(avg[top_idx])

                    if top_prob >= args.conf:
                        if last_emitted == top_idx:
                            same_count += 1
                        else:
                            last_emitted = top_idx
                            same_count = 1
                    else:
                        last_emitted = None
                        same_count = 0

                    if same_count >= args.stable:
                        predicted_label = top_idx
                        predicted_prob = top_prob
                        last_emitted = None
                        same_count = 0

                        # CHANGED: update last displayed prediction when a stable prediction is found
                        last_display_label = predicted_label  # CHANGED
                        last_display_prob = predicted_prob    # CHANGED

                inference_end = time.perf_counter()
                inference_time = inference_end - inference_start
                perf_metrics['inference_times'].append(inference_time)
                inference_count += 1
                
                # Calculate model FPS (inverse of average inference time)
                if perf_metrics['inference_times']:
                    avg_inference = mean(perf_metrics['inference_times'])
                    perf_metrics['avg_inference_time'] = avg_inference
                    perf_metrics['model_fps'] = 1.0 / avg_inference if avg_inference > 0 else 0
            
            frame_end = time.time()
            frame_time = frame_end - frame_start
            perf_metrics['frame_times'].append(frame_time)
            
            if perf_metrics['frame_times']:
                avg_frame_time = mean(perf_metrics['frame_times'])
                perf_metrics['overall_fps'] = 1.0 / avg_frame_time if avg_frame_time > 0 else 0

            frame_count += 1
            
            # Print stats every second
            current_time = time.time()
            if current_time - last_fps_update >= 1.0:
                print(f"\rFrame: {frame_count} | "
                    f"Overall FPS: {perf_metrics['overall_fps']:.1f} | "
                    f"Model FPS: {perf_metrics['model_fps']:.1f} | "
                    f"Inference: {perf_metrics['avg_inference_time']*1000:.1f}ms", 
                    end='', flush=True)
                last_fps_update = current_time
            
            # CHANGED: show last_display_label if no new prediction this frame
            display_label = predicted_label if predicted_label is not None else last_display_label  # CHANGED
            display_prob = predicted_prob if predicted_label is not None else last_display_prob     # CHANGED

            # Draw prediction overlay (NO SKELETON)
            elapsed = current_time - start_time
            out_frame = draw_prediction_overlay(frame, display_label, display_prob, frame_count, elapsed, perf_metrics['overall_fps'])

            display_scale = 0.5  
            display_frame = cv2.resize(out_frame, None, fx=display_scale, fy=display_scale)
            cv2.imshow(f"Action Prediction - {args.video} (q=quit, p=pause)", display_frame)
            if writer:
                writer.write(out_frame)

            frame_idx += 1

        # key handling
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Quit pressed. Exiting.")
            break
        if key == ord('p'):
            paused = not paused
            print("Paused." if paused else "Resumed.")

    # cleanup
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"\n\n{'='*50}")
    print("PERFORMANCE SUMMARY:")
    print(f"{'='*50}")
    print(f"Total frames processed: {frame_count}")
    print(f"Total time: {time.time() - start_time:.2f} seconds")
    print(f"Average overall FPS: {frame_count/(time.time() - start_time):.1f}")
    if inference_count > 0:
        print(f"Total inferences: {inference_count}")
        print(f"Average inference time: {mean(perf_metrics['inference_times'])*1000:.1f} ms")
        print(f"Average model FPS: {perf_metrics['model_fps']:.1f}")
    print(f"{'='*50}")

    print(f"Finished. Processed {frame_idx} frames.")
    print(f"Saved: {args.out if args.out else 'no file'}")

# ---------------------------
# python inference2-noskeleton-stride.py --video 0291-L.avi --skel data-0291-L.txt --model_ckpt ckpt-50.pt --out out_msg3d-ssnet-50_0291-L_stride50.mp4 --window 255 --conf 0.5 --stable 3 --class_names classes_pkummd.txt
# ---------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Video action prediction without skeleton overlay")
    p.add_argument('--video', required=True, help='Input video file')
    p.add_argument('--skel', required=True, help='Skeleton data file')
    p.add_argument('--model_ckpt', required=True, help='Model checkpoint file')
    p.add_argument('--out', required=True, help='Output video file (mp4)')
    p.add_argument('--window', type=int, default=255, help='Window size for prediction')
    p.add_argument('--stride', type=int, default=1,
                   help='stride for sliding window (run inference every N frames). Default=1 (every frame).')
    p.add_argument('--person', type=int, default=0, help='Person index to use')
    p.add_argument('--center-root', action='store_true', help='Center root joint')
    p.add_argument('--yaw', type=float, default=0.0, help='Yaw rotation angle')
    p.add_argument('--pitch', type=float, default=0.0, help='Pitch rotation angle')
    p.add_argument('--roll', type=float, default=0.0, help='Roll rotation angle')
    p.add_argument('--smoothing', type=int, default=5, help='Smoothing window size')
    p.add_argument('--conf', type=float, default=0.6, help='Confidence threshold')
    p.add_argument('--stable', type=int, default=3, help='Stable frames required')
    p.add_argument('--max_distance', type=float, default=300.0, help='Max distance parameter')
    p.add_argument('--device', default='cuda', choices=['cuda','cpu'], help='Device to use')
    p.add_argument('--class_names', default='classes_pkummd.txt', help='File with class names (one per line)')
    
    args = p.parse_args()

    if args.class_names:
        with open(args.class_names) as f:
            args.class_names = [ln.strip() for ln in f if ln.strip()]
    else:
        args.class_names = None


    realtime_save_show_no_skeleton(args)
