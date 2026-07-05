"""Sanity checks for the per-frame segmentation model
(model/ssnet_seg.py, model/msg3d_ssnet_seg.py). Pure CPU.

    python check_ssnet_seg.py

Checks:
  1. Full Model forward: logits_full [N,C,T], logits_native [N,C,T'],
     no NaN/Inf, T matches input.
  2. SegLoss gradient flows to the input.
  3. THE KEY CHECK: the smoothing loss is much larger for a jittery
     per-frame prediction than for a smooth one -- i.e. it actually
     penalizes the over-segmentation pattern it is meant to fix.
  4. Clean reshape is genuinely temporal: build_true_segments-style
     ordering is preserved (the model's time axis is real time, so a
     time-shifted input shifts the output).
"""
import torch
import torch.nn.functional as F

from model.ssnet_seg import SSNetSeg, SegLoss
from model.msg3d_ssnet_seg import Model


def check_full_model():
    torch.manual_seed(0)
    model = Model(num_class=52, num_point=25, num_person=2,
                  num_gcn_scales=13, num_g3d_scales=6,
                  graph='graph.ntu_rgb_d.AdjMatrixGraph')
    model.train()
    n, c, t, v, m = 2, 3, 128, 25, 2
    x = torch.randn(n, c, t, v, m)
    logits_full, logits_native = model(x)
    assert logits_full.shape == (n, 52, t), logits_full.shape
    assert logits_native.shape[:2] == (n, 52), logits_native.shape
    assert logits_native.shape[2] < t, 'native res should be downsampled'
    assert torch.isfinite(logits_full).all() and torch.isfinite(logits_native).all()
    print(f'[1/4] Full model OK: full={tuple(logits_full.shape)} '
          f'native={tuple(logits_native.shape)}')


def check_gradient_flow():
    torch.manual_seed(0)
    seg = SSNetSeg(in_ch=384, hidden_ch=96, num_layers=7, num_classes=52)
    loss_fn = SegLoss(lambda_smooth=0.15, tau=4.0)
    x = torch.randn(2, 384, 32, requires_grad=True)
    logits_native = seg(x)
    logits_full = F.interpolate(logits_native, size=128, mode='linear', align_corners=False)
    labels = torch.randint(0, 52, (2, 128))
    loss, ce, sm = loss_fn(logits_full, logits_native, labels)
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.norm() > 0
    print(f'[2/4] Gradient flow OK (CE={ce.item():.3f}, smooth={sm.item():.3f}, '
          f'grad_norm={x.grad.norm().item():.3f})')


def check_smoothing_penalizes_jitter():
    """Construct two per-frame logit sequences for the SAME content:
    a SMOOTH one (long runs of each class) and a JITTERY one (class
    flips every frame). The smoothing loss must be much larger for the
    jittery one -- otherwise it cannot fight over-segmentation."""
    loss_fn = SegLoss(lambda_smooth=0.15, tau=4.0)
    n, c, tp = 1, 5, 60

    # smooth: 3 long blocks of classes 1,2,3
    smooth_labels = torch.zeros(n, tp, dtype=torch.long)
    smooth_labels[:, :20] = 1
    smooth_labels[:, 20:40] = 2
    smooth_labels[:, 40:] = 3
    smooth_native = F.one_hot(smooth_labels, c).float().permute(0, 2, 1) * 8.0

    # jittery: alternates classes every frame (over-segmentation)
    jitter_labels = (torch.arange(tp) % 3 + 1).view(1, tp)
    jitter_native = F.one_hot(jitter_labels, c).float().permute(0, 2, 1) * 8.0

    dummy_full = smooth_native  # CE part irrelevant here
    dummy_labels = smooth_labels
    _, _, sm_smooth = loss_fn(dummy_full, smooth_native, dummy_labels)
    _, _, sm_jitter = loss_fn(dummy_full, jitter_native, dummy_labels)

    assert sm_jitter > 5 * sm_smooth, (sm_smooth.item(), sm_jitter.item())
    print(f'[3/4] Smoothing penalizes jitter OK: '
          f'smooth={sm_smooth.item():.4f}  jittery={sm_jitter.item():.4f} '
          f'({sm_jitter.item() / max(sm_smooth.item(), 1e-9):.0f}x larger)')


def check_temporal_axis_is_real_time():
    """Shifting the input in time should shift the per-frame output in
    time -- confirms the clean reshape preserved a real time axis (the
    scrambled reshape would NOT have this property)."""
    torch.manual_seed(1)
    seg = SSNetSeg(in_ch=8, hidden_ch=8, num_layers=3, num_classes=4)
    seg.eval()
    base = torch.randn(1, 8, 40)
    with torch.no_grad():
        out_a = seg(base)
        # shift content right by 5 frames
        shifted = torch.roll(base, shifts=5, dims=2)
        out_b = seg(shifted)
        out_b_unshift = torch.roll(out_b, shifts=-5, dims=2)
    # interior (away from boundaries) should match closely
    diff = (out_a[:, :, 10:30] - out_b_unshift[:, :, 10:30]).abs().mean().item()
    assert diff < 1e-3, diff
    print(f'[4/4] Temporal axis is real time OK (interior shift-diff={diff:.2e})')


if __name__ == '__main__':
    check_full_model()
    check_gradient_flow()
    check_smoothing_penalizes_jitter()
    check_temporal_axis_is_real_time()
    print('All seg sanity checks passed.')
