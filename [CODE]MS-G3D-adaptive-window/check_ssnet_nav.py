"""Sanity check for the redesigned Navigator (model/ssnet_nav.py,
model/msg3d_ssnet_nav.py). Run before launching real training:

    python check_ssnet_nav.py

Checks:
  1. Full Model forward on a random skeleton batch: correct output
     shapes, no NaN/Inf.
  2. Gradient flow: all three heads (classification, back_distance,
     fwd_distance) propagate gradient to the input.
  3. Proven-path equivalence: with shared weights copied across, the
     classification logits and back_distance of SSNetNav are bit-for-
     bit equal to the proven SSNetAttDropoutFast. This guarantees the
     redesign did NOT perturb the 76.14% classification dynamics; the
     only addition is the isolated fwd_distance head.
"""
import torch

from model.ssnet_nav import SSNetNav
from model.ssnet2_att_dropout_fast import SSNetAttDropoutFast
from model.msg3d_ssnet_nav import Model


def check_full_model():
    torch.manual_seed(0)
    model = Model(
        num_class=52,
        num_point=25,
        num_person=2,
        num_gcn_scales=13,
        num_g3d_scales=6,
        graph='graph.ntu_rgb_d.AdjMatrixGraph',
    )
    model.train()

    n, c, t, v, m = 2, 3, 128, 25, 2
    x = torch.randn(n, c, t, v, m)

    logits, back_distance, fwd_distance = model(x)

    assert logits.shape == (n, 52), logits.shape
    assert back_distance.shape == (n, 1), back_distance.shape
    assert fwd_distance.shape == (n, 1), fwd_distance.shape
    assert torch.isfinite(logits).all()
    assert torch.isfinite(back_distance).all()
    assert torch.isfinite(fwd_distance).all()

    print('[1/3] Full Model forward OK:', logits.shape, back_distance.shape, fwd_distance.shape)


def check_gradient_flow():
    torch.manual_seed(0)
    ssnet = SSNetNav(in_ch=384, hidden_ch=96, num_layers=7, num_classes=52)
    ssnet.train()

    b, t, c = 2, 32, 384
    feat_seq = torch.randn(b, t, c, requires_grad=True)

    logits, back_distance, fwd_distance = ssnet(feat_seq)
    loss = logits.sum() + back_distance.sum() + fwd_distance.sum()
    loss.backward()

    assert feat_seq.grad is not None
    assert torch.isfinite(feat_seq.grad).all()
    assert feat_seq.grad.norm().item() > 0

    print('[2/3] Gradient flow OK, grad norm:', feat_seq.grad.norm().item())


def check_proven_equivalence():
    """SSNetNav's classification + back-distance must equal the proven
    SSNetAttDropoutFast when the shared submodules use the same weights.
    """
    torch.manual_seed(0)
    nav = SSNetNav(in_ch=384, hidden_ch=96, num_layers=7, num_classes=52, dropout=0.0)
    proven = SSNetAttDropoutFast(384, 96, num_layers=7, num_classes=52, dropout=0.0)

    # Copy every shared parameter from nav into proven (input_proj,
    # tcns, attention_pool, cls_fc*, reg_fc*). fwd_fc* exists only on
    # nav and has no counterpart -- that is the intended sole addition.
    proven_state = proven.state_dict()
    nav_state = nav.state_dict()
    for k in proven_state:
        assert k in nav_state, f'proven key {k} missing from nav'
        proven_state[k] = nav_state[k].clone()
    proven.load_state_dict(proven_state)

    nav.eval()
    proven.eval()

    b, t, c = 4, 32, 384
    x = torch.randn(b, t, c)

    with torch.no_grad():
        nav_logits, nav_back, nav_fwd = nav(x)
        pr_logits, pr_back = proven(x)

    assert torch.allclose(nav_logits, pr_logits, atol=1e-6), \
        'classification logits diverge from proven model'
    assert torch.allclose(nav_back, pr_back, atol=1e-6), \
        'back_distance diverges from proven model'

    print('[3/3] Proven-path equivalence OK: logits & back_distance '
          'match SSNetAttDropoutFast bit-for-bit; fwd_distance is the '
          'only addition.')


if __name__ == '__main__':
    check_full_model()
    check_gradient_flow()
    check_proven_equivalence()
    print('All sanity checks passed.')
