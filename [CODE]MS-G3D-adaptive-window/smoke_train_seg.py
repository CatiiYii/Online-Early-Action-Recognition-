"""CPU smoke test for the per-frame segmentation training loop on real
PKU-MMD data (3-video smoke split). Confirms feeder -> model -> SegLoss
-> backward runs end to end and loss/frame-acc move."""
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from feeders.pku_feeder_seg import Feeder
from model.msg3d_ssnet_seg import Model
from model.ssnet_seg import SegLoss


def main():
    torch.manual_seed(0)
    ds = Feeder(
        data_dir='data/pkummd/Data/PKU_Skeleton_Renew',
        label_dir='data/pkummd/Label',
        length_dir='data/pkummd/Length',
        split_path='data/pkummd/Split/smoke-test-split.txt',
        mode='train', window_size=64, stride=32,
    )
    print(f'Train windows: {len(ds)}')
    loader = DataLoader(ds, batch_size=2, shuffle=True, drop_last=True)

    model = Model(num_class=52, num_point=25, num_person=2,
                  num_gcn_scales=13, num_g3d_scales=6,
                  graph='graph.ntu_rgb_d.AdjMatrixGraph')
    model.train()
    loss_fn = SegLoss(lambda_smooth=0.15, tau=4.0)
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    first, last = None, None
    step = 0
    for epoch in range(2):
        for data, labels, idx in loader:
            data = data.float()
            labels = labels.long()
            optimizer.zero_grad()
            logits_full, logits_native = model(data)
            loss, ce, sm = loss_fn(logits_full, logits_native, labels)
            loss.backward()
            optimizer.step()
            assert torch.isfinite(loss).all()
            facc = (logits_full.argmax(1) == labels).float().mean().item()
            step += 1
            if first is None:
                first = loss.item()
            last = loss.item()
            if step <= 6 or step % 20 == 0:
                print(f'epoch {epoch} step {step}: loss={loss.item():.4f} '
                      f'CE={ce.item():.4f} smooth={sm.item():.4f} frame_acc={facc:.3f}')
    print(f'First loss {first:.4f} -> last loss {last:.4f}. Smoke seg train OK.')


if __name__ == '__main__':
    main()
