#!/usr/bin/env python
"""Training / eval entry point for the per-frame segmentation model
(model.msg3d_ssnet_seg + model.ssnet_seg.SegLoss).

Why this exists (diagnosis from the baseline's own eval log):
    The windowed classify-last-frame pipeline scores precision ~9%
    at IoU 0.1 -- it emits ~10x more segments than exist (massive
    over-segmentation), which is what tanks F1/mAP/AP even though
    per-window top-1 (76%) and recall (85%) are fine. The fix is to
    predict every frame in one pass and add an MS-TCN temporal
    smoothing loss so neighbouring frames agree, collapsing the
    spurious fragments. As a bonus, dense eval needs only
    ~num_frames/eval_stride model calls instead of one-per-frame, so
    evaluation (and the equivalent sliding at train time) is far
    faster.

The baseline (main_ssnet.py and friends) is left completely intact.
"""
from __future__ import print_function
import os
import time
import yaml
import pprint
import random
import pickle
import shutil
import inspect
import argparse
from collections import OrderedDict, defaultdict

import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from tensorboardX import SummaryWriter
from torch.optim.lr_scheduler import MultiStepLR
import apex

from utils import count_params, import_class, f1, ap, aggregate_mapa
from main_ssnet import frames_to_segments, init_seed, format_duration, str2bool
from main_ssnet_nav import build_true_segments


def _extract_seg_window(dataset, g_start):
    """Extract+preprocess a full window starting at global index
    g_start, mirroring Feeder.__getitem__ (used by the dense eval walk
    which visits start positions not enumerated in the Dataset)."""
    W = dataset.window_size
    data_window = dataset.data[g_start:g_start + W]
    data_window = data_window.reshape(-1, 2, 25, 3)
    data_window = data_window @ dataset.rotation_matrix
    data_window = np.transpose(data_window, (3, 0, 2, 1))
    return np.ascontiguousarray(data_window.astype(np.float32))


def get_parser():
    parser = argparse.ArgumentParser(description='MS-G3D per-frame segmentation')
    parser.add_argument('--work-dir', type=str, default='work_dir/ntu/xsub/msg3d_seg_test')
    parser.add_argument('--model_saved_name', default='')
    parser.add_argument('--config',
                        default='./config/nturgbd-cross-subject/train_joint_msg3d_ssnet_seg.yaml')
    parser.add_argument('--assume-yes', action='store_true')
    parser.add_argument('--phase', default='train')
    parser.add_argument('--save-score', type=str2bool, default=False)

    parser.add_argument('--seed', type=int, default=random.randrange(200))
    parser.add_argument('--log-interval', type=int, default=100)
    parser.add_argument('--save-interval', type=int, default=1)
    parser.add_argument('--eval-interval', type=int, default=1)
    parser.add_argument('--eval-start', type=int, default=1)
    parser.add_argument('--print-log', type=str2bool, default=True)
    parser.add_argument('--show-topk', type=int, default=[1, 5], nargs='+')

    parser.add_argument('--feeder', default='feeders.pku_feeder_seg.Feeder')
    parser.add_argument('--num-worker', type=int, default=os.cpu_count())
    parser.add_argument('--train-feeder-args', default=dict())
    parser.add_argument('--test-feeder-args', default=dict())

    parser.add_argument('--model', default=None)
    parser.add_argument('--model-args', type=dict, default=dict())
    parser.add_argument('--weights', default=None)
    parser.add_argument('--ignore-weights', type=str, default=[], nargs='+')
    parser.add_argument('--half', action='store_true')
    parser.add_argument('--amp-opt-level', type=int, default=1)

    parser.add_argument('--base-lr', type=float, default=0.01)
    parser.add_argument('--step', type=int, default=[20, 40, 60], nargs='+')
    parser.add_argument('--device', type=int, default=0, nargs='+')
    parser.add_argument('--optimizer', default='SGD')
    parser.add_argument('--nesterov', type=str2bool, default=False)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--test-batch-size', type=int, default=8)
    parser.add_argument('--forward-batch-size', type=int, default=4)
    parser.add_argument('--start-epoch', type=int, default=0)
    parser.add_argument('--num-epoch', type=int, default=50)
    parser.add_argument('--weight-decay', type=float, default=0.0005)
    parser.add_argument('--optimizer-states', type=str)
    parser.add_argument('--checkpoint', type=str)
    parser.add_argument('--debug', type=str2bool, default=False)

    # Segmentation-specific.
    parser.add_argument('--lambda-smooth', type=float, default=0.15,
                         help='weight of the MS-TCN temporal smoothing loss')
    parser.add_argument('--smooth-tau', type=float, default=4.0,
                         help='truncation threshold of the smoothing loss')
    parser.add_argument('--eval-stride', type=int, default=64,
                         help='dense-eval window step; smaller = more overlap-averaging')
    return parser


class Processor():
    def __init__(self, arg):
        self.arg = arg
        self.save_arg()
        if arg.phase == 'train':
            arg.train_feeder_args['debug'] = arg.train_feeder_args.get('debug', False) or self.arg.debug
            logdir = os.path.join(arg.work_dir, 'trainlogs')
            if not arg.train_feeder_args['debug']:
                if os.path.isdir(logdir):
                    print(f'log_dir {logdir} already exists')
                    answer = 'y' if arg.assume_yes else input('delete it? [y]/n:')
                    if answer.lower() in ('y', ''):
                        shutil.rmtree(logdir)
                        print('Dir removed:', logdir)
                self.train_writer = SummaryWriter(os.path.join(logdir, 'train'), 'train')
                self.val_writer = SummaryWriter(os.path.join(logdir, 'val'), 'val')
            else:
                self.train_writer = SummaryWriter(os.path.join(logdir, 'debug'), 'debug')

        self.load_model()
        self.load_param_groups()
        self.load_optimizer()
        self.load_lr_scheduler()
        self.load_data()

        self.global_step = 0
        self.lr = self.arg.base_lr
        self.best_acc = float('-inf')
        self.best_acc_epoch = 0
        self.total_train_time = 0.0
        self.total_eval_time = 0.0

        if self.arg.half:
            self.model, self.optimizer = apex.amp.initialize(
                self.model, self.optimizer, opt_level=f'O{self.arg.amp_opt_level}')
        if type(self.arg.device) is list and len(self.arg.device) > 1:
            self.model = nn.DataParallel(self.model, device_ids=self.arg.device,
                                         output_device=self.output_device)

    def load_model(self):
        output_device = self.arg.device[0] if type(self.arg.device) is list else self.arg.device
        self.output_device = output_device
        Model = import_class(self.arg.model)
        SegLoss = import_class('model.ssnet_seg.SegLoss')

        shutil.copy2(inspect.getfile(Model), self.arg.work_dir)
        shutil.copy2(os.path.join('.', __file__), self.arg.work_dir)

        self.model = Model(**self.arg.model_args).cuda(output_device)
        self.loss = SegLoss(
            lambda_smooth=self.arg.lambda_smooth,
            tau=self.arg.smooth_tau,
        ).cuda(output_device)
        self.print_log(f'Model total number of params: {count_params(self.model)}')

        if self.arg.weights:
            self.print_log(f'Loading weights from {self.arg.weights}')
            weights = torch.load(self.arg.weights)
            weights = OrderedDict(
                [[k.split('module.')[-1], v.cuda(output_device)] for k, v in weights.items()])
            for w in self.arg.ignore_weights:
                weights.pop(w, None)
            try:
                self.model.load_state_dict(weights)
            except RuntimeError:
                state = self.model.state_dict()
                state.update({k: v for k, v in weights.items()
                              if k in state and state[k].shape == v.shape})
                self.model.load_state_dict(state)

    def load_param_groups(self):
        self.param_groups = defaultdict(list)
        for name, params in self.model.named_parameters():
            self.param_groups['other'].append(params)
        self.optim_param_groups = {'other': {'params': self.param_groups['other']}}

    def load_optimizer(self):
        params = list(self.optim_param_groups.values())
        if self.arg.optimizer == 'SGD':
            self.optimizer = optim.SGD(params, lr=self.arg.base_lr, momentum=0.9,
                                       nesterov=self.arg.nesterov, weight_decay=self.arg.weight_decay)
        elif self.arg.optimizer == 'Adam':
            self.optimizer = optim.Adam(params, lr=self.arg.base_lr, weight_decay=self.arg.weight_decay)
        else:
            raise ValueError(f'Unsupported optimizer: {self.arg.optimizer}')
        if self.arg.checkpoint is not None:
            self.optimizer.load_state_dict(torch.load(self.arg.checkpoint)['optimizer_states'])

    def load_lr_scheduler(self):
        self.lr_scheduler = MultiStepLR(self.optimizer, milestones=self.arg.step, gamma=0.1)
        if self.arg.checkpoint is not None:
            self.lr_scheduler.load_state_dict(torch.load(self.arg.checkpoint)['lr_scheduler_states'])

    def load_data(self):
        Feeder = import_class(self.arg.feeder)
        self.data_loader = dict()

        def worker_seed_fn(worker_id):
            return init_seed(self.arg.seed + worker_id + 1)

        if self.arg.phase == 'train':
            self.train_dataset = Feeder(**self.arg.train_feeder_args)
            self.data_loader['train'] = torch.utils.data.DataLoader(
                dataset=self.train_dataset, batch_size=self.arg.batch_size, shuffle=True,
                num_workers=self.arg.num_worker, drop_last=True, worker_init_fn=worker_seed_fn)

        self.test_dataset = Feeder(**self.arg.test_feeder_args)
        self.data_loader['test'] = torch.utils.data.DataLoader(
            dataset=self.test_dataset, batch_size=self.arg.test_batch_size, shuffle=False,
            num_workers=self.arg.num_worker, drop_last=False, worker_init_fn=worker_seed_fn)

    def save_arg(self):
        arg_dict = vars(self.arg)
        if not os.path.exists(self.arg.work_dir):
            os.makedirs(self.arg.work_dir)
        with open(os.path.join(self.arg.work_dir, 'config.yaml'), 'w') as f:
            yaml.dump(arg_dict, f)

    def print_log(self, s, print_time=True):
        if print_time:
            s = f'[ {time.asctime(time.localtime(time.time()))} ] {s}'
        print(s)
        if self.arg.print_log:
            with open(os.path.join(self.arg.work_dir, 'log.txt'), 'a') as f:
                print(s, file=f)

    def record_time(self):
        self.cur_time = time.time()
        return self.cur_time

    def split_time(self):
        t = time.time() - self.cur_time
        self.record_time()
        return t

    def synchronize_cuda(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.output_device)

    def save_states(self, epoch, states, out_folder, out_name):
        out_folder_path = os.path.join(self.arg.work_dir, out_folder)
        os.makedirs(out_folder_path, exist_ok=True)
        torch.save(states, os.path.join(out_folder_path, out_name))

    def save_checkpoint(self, epoch, out_folder='checkpoints'):
        state_dict = {'epoch': epoch,
                      'optimizer_states': self.optimizer.state_dict(),
                      'lr_scheduler_states': self.lr_scheduler.state_dict()}
        self.save_states(epoch, state_dict, out_folder,
                         f'checkpoint-{epoch}-{int(self.global_step)}.pt')

    def save_weights(self, epoch, out_folder='weights', weights_name=None):
        weights = OrderedDict([[k.split('module.')[-1], v.cpu()]
                               for k, v in self.model.state_dict().items()])
        if weights_name is None:
            weights_name = f'weights-{epoch}-{int(self.global_step)}.pt'
        self.save_states(epoch, weights, out_folder, weights_name)

    def train(self, epoch, save_model=False):
        self.synchronize_cuda()
        epoch_start_time = time.perf_counter()
        self.model.train()
        loader = self.data_loader['train']
        loss_values, cls_values, smooth_values, acc_values = [], [], [], []
        self.record_time()
        timer = dict(dataloader=0.001, model=0.001, statistics=0.001)

        current_lr = self.optimizer.param_groups[0]['lr']
        self.print_log(f'Training epoch: {epoch + 1}, LR: {current_lr:.5f}')

        process = tqdm(loader, desc=f'Epoch {epoch + 1}', dynamic_ncols=False,
                       ncols=110, mininterval=1.0, leave=True)
        for batch_idx, (data, labels, index) in enumerate(process):
            self.global_step += 1
            with torch.no_grad():
                data = data.float().cuda(self.output_device)
                labels = labels.long().cuda(self.output_device)
            timer['dataloader'] += self.split_time()

            self.optimizer.zero_grad()
            real_bs = self.arg.forward_batch_size
            splits = len(data) // real_bs
            assert len(data) % real_bs == 0, 'forward-batch-size must divide batch-size!'

            for split_id in range(splits):
                left, right = split_id * real_bs, (split_id + 1) * real_bs
                bd, bl = data[left:right], labels[left:right]

                logits_full, logits_native = self.model(bd)
                loss, cls_loss, smooth_loss = self.loss(logits_full, logits_native, bl)
                loss = loss / splits

                if self.arg.half:
                    with apex.amp.scale_loss(loss, self.optimizer) as scaled_loss:
                        scaled_loss.backward()
                else:
                    loss.backward()

                loss_values.append(loss.item() * splits)
                cls_values.append(cls_loss.item())
                smooth_values.append(smooth_loss.item())
                frame_acc = (logits_full.argmax(1) == bl).float().mean().item()
                acc_values.append(frame_acc)
                timer['model'] += self.split_time()
                process.set_postfix(loss=f'{loss.item() * splits:.3f}', facc=f'{frame_acc:.3f}')

            self.optimizer.step()
            self.lr = self.optimizer.param_groups[0]['lr']
            timer['statistics'] += self.split_time()
            del logits_full, logits_native, loss

        self.train_writer.add_scalar('loss', np.mean(loss_values), self.global_step)
        self.train_writer.add_scalar('frame_acc', np.mean(acc_values), self.global_step)
        self.print_log(
            f'\tMean loss: {np.mean(loss_values):.4f} '
            f'(CE {np.mean(cls_values):.4f}, Smooth {np.mean(smooth_values):.4f}), '
            f'frame-acc {np.mean(acc_values):.4f}')
        self.print_log('\tTime: [Data]{dataloader} [Net]{model}'.format(
            **{k: f'{int(round(v * 100 / sum(timer.values()))):02d}%' for k, v in timer.items()}))

        self.lr_scheduler.step()
        if save_model:
            self.save_weights(epoch + 1)
            self.save_checkpoint(epoch + 1)

        self.synchronize_cuda()
        elapsed = time.perf_counter() - epoch_start_time
        self.total_train_time += elapsed
        self.print_log(f'\tTraining epoch time: {format_duration(elapsed)} ({elapsed:.2f}s)')

    def eval_quick(self, epoch, loader_name='test'):
        """Cheap batched per-frame accuracy for best-checkpoint
        selection (no dense stitching)."""
        self.model.eval()
        correct, total, loss_values = 0, 0, []
        with torch.no_grad():
            for data, labels, index in tqdm(self.data_loader[loader_name],
                                            desc=f'Eval {loader_name}', ncols=110, leave=True):
                data = data.float().cuda(self.output_device)
                labels = labels.long().cuda(self.output_device)
                logits_full, logits_native = self.model(data)
                loss, _, _ = self.loss(logits_full, logits_native, labels)
                loss_values.append(loss.item())
                pred = logits_full.argmax(1)
                correct += (pred == labels).sum().item()
                total += labels.numel()
        frame_acc = correct / max(total, 1)
        if frame_acc > self.best_acc:
            self.best_acc = frame_acc
            self.best_acc_epoch = epoch + 1
            self.save_weights(epoch + 1, weights_name='best_weights.pt')
            self.print_log(f'Saved best weights at epoch {epoch + 1}, frame-acc: {frame_acc:.4f}')
        self.print_log(f'\tMean {loader_name} loss: {np.mean(loss_values):.4f}, '
                       f'frame-acc: {frame_acc:.4f}')
        if self.arg.phase == 'train' and not self.arg.debug:
            self.val_writer.add_scalar('frame_acc', frame_acc, self.global_step)

    def _report_metrics(self, lst, ground, f_AP, tag='SEG'):
        thresholds = [0.1, 0.3, 0.5, 0.7]
        number_label = 52
        lst_a = aggregate_mapa(lst, number_label)
        ground_a = aggregate_mapa(ground, number_label)
        self.print_log(f"=== {tag}: {len(lst)} proposals vs {len(ground)} GT ===")
        f_AP.write(f"=== {tag}: {len(lst)} proposals vs {len(ground)} GT ===\n")
        for th in thresholds:
            try:
                ap_score = ap(list(lst), th, ground) if lst and ground else 0.0
            except Exception:
                ap_score = 0.0
            mAP_action = sum(ap(lst_a[x + 1], th, ground_a[x + 1])
                             for x in range(number_label - 1)) / (number_label - 1)
            try:
                f1v, tp, fp, fn = f1(list(lst), th, ground)
            except Exception:
                f1v, tp, fp, fn = 0.0, 0, 0, 0
            self.print_log(f"  IoU {th:.2f}: AP={ap_score:.3f} mAP={mAP_action:.3f} "
                           f"F1={f1v:.3f} (TP={tp} FP={fp} FN={fn})")
            f_AP.write(f"  IoU {th:.2f}: AP={ap_score:.3f} mAP={mAP_action:.3f} "
                       f"F1={f1v:.3f} TP={tp} FP={fp} FN={fn}\n")
        dAP = sum(ap(list(lst), (r + 1) * 0.05, ground) for r in range(20)) / 20 if lst and ground else 0.0
        self.print_log(f"  2D-AP: {dAP:.3f}")
        f_AP.write(f"  2D-AP: {dAP:.3f}\n")
        return dAP

    def eval(self, epoch, save_score=False, loader_name=['test'], wrong_file=None,
             result_file=None, full_metrics=True):
        if epoch + 1 < self.arg.eval_start:
            return
        if not full_metrics:
            self.eval_quick(epoch, loader_name=loader_name[0])
            return

        self.synchronize_cuda()
        eval_start_time = time.perf_counter()
        AP_log = os.path.join(self.arg.work_dir, f'eval_AP_epoch{epoch + 1}.txt')
        f_AP = open(AP_log, 'w')

        dataset = self.test_dataset
        W = dataset.window_size
        eval_stride = max(1, int(self.arg.eval_stride))
        num_class = self.arg.model_args['num_class']

        l_p, i_p, c_p = [], [], []
        num_calls, num_frames_total = 0, 0

        with torch.no_grad():
            self.model.eval()
            self.print_log(f'Eval epoch (dense per-frame stitch): {epoch + 1}')
            for info in tqdm(dataset.video_infos, desc='Dense eval', ncols=110):
                vstart, n = int(info['offset']), int(info['num_frames'])
                if n < W:
                    continue
                logit_sum = np.zeros((num_class, n), dtype=np.float32)
                counts = np.zeros(n, dtype=np.float32)

                starts = list(range(0, n - W + 1, eval_stride))
                if starts[-1] != n - W:
                    starts.append(n - W)

                for ls in starts:
                    window = _extract_seg_window(dataset, vstart + ls)
                    wt = torch.from_numpy(window).unsqueeze(0).float().cuda(self.output_device)
                    logits_full, _ = self.model(wt)            # [1, C, W]
                    lf = logits_full.squeeze(0).cpu().numpy()  # [C, W]
                    logit_sum[:, ls:ls + W] += lf
                    counts[ls:ls + W] += 1.0
                    num_calls += 1

                counts[counts == 0] = 1.0
                avg = logit_sum / counts[None, :]
                probs = np.exp(avg - avg.max(axis=0, keepdims=True))
                probs /= probs.sum(axis=0, keepdims=True)
                preds = avg.argmax(axis=0)
                conf = probs.max(axis=0)

                for t in range(n):
                    i_p.append(vstart + t)
                    l_p.append(int(preds[t]))
                    c_p.append(float(conf[t]))
                num_frames_total += n

        last_idx = i_p[-1] if i_p else 0
        lst = frames_to_segments(l_p, i_p, c_p, last_idx, skip_label=0, conf_mode='mean')
        ground = build_true_segments(dataset, skip_label=0)

        self.print_log(f"Model calls: {num_calls} for {num_frames_total} frames "
                       f"(~{num_frames_total / max(num_calls, 1):.1f} frames/call; "
                       f"dense stride=1 would need {num_frames_total} calls)")
        f_AP.write(f"Model calls: {num_calls}, frames: {num_frames_total}\n")
        seg_2dAP = self._report_metrics(lst, ground, f_AP, tag='SEG (per-frame + smoothing)')

        f_AP.write(f"\nproposals ({len(lst)}):\n{lst}\n\ngrounds ({len(ground)}):\n{ground}")
        f_AP.close()

        if self.arg.phase == 'train' and not self.arg.debug:
            self.val_writer.add_scalar('seg_2dAP', seg_2dAP, self.global_step)
            self.val_writer.add_scalar('seg_num_calls', num_calls, self.global_step)

        if save_score:
            with open(f'{self.arg.work_dir}/epoch{epoch + 1}_seg_proposals.pkl', 'wb') as f:
                pickle.dump({'proposals': lst, 'grounds': ground}, f)

        self.synchronize_cuda()
        elapsed = time.perf_counter() - eval_start_time
        self.total_eval_time += elapsed
        self.print_log(f'\tEvaluation time: {format_duration(elapsed)} ({elapsed:.2f}s)')
        torch.cuda.empty_cache()

    def start(self):
        if self.arg.phase == 'train':
            self.print_log(f'Parameters:\n{pprint.pformat(vars(self.arg))}\n')
            self.print_log(f'Model total number of params: {count_params(self.model)}')
            for epoch in range(self.arg.start_epoch, self.arg.num_epoch):
                save_model = ((epoch + 1) % self.arg.save_interval == 0) or (epoch + 1 == self.arg.num_epoch)
                self.train(epoch, save_model=save_model)
                should_eval = (epoch + 1) >= self.arg.eval_start and (
                    (epoch + 1) % self.arg.eval_interval == 0 or (epoch + 1) == self.arg.num_epoch)
                if should_eval:
                    self.eval(epoch, full_metrics=False)

            best_weights_path = os.path.join(self.arg.work_dir, 'weights', 'best_weights.pt')
            if os.path.exists(best_weights_path):
                best_weights = torch.load(best_weights_path, map_location=f'cuda:{self.output_device}')
                if isinstance(self.model, nn.DataParallel):
                    best_weights = OrderedDict((f'module.{k}', v) for k, v in best_weights.items())
                self.model.load_state_dict(best_weights)
                self.print_log(f'Final dense eval using best epoch: {self.best_acc_epoch}')
            self.eval(self.best_acc_epoch - 1 if self.best_acc_epoch else self.arg.num_epoch - 1,
                      save_score=self.arg.save_score, full_metrics=True)

            self.print_log(f'Best frame-acc: {self.best_acc} @ epoch {self.best_acc_epoch}')
            self.print_log(f'Total training time: {format_duration(self.total_train_time)}')
            self.print_log(f'Total evaluation time: {format_duration(self.total_eval_time)}')

        elif self.arg.phase == 'test':
            if self.arg.weights is None:
                raise ValueError('Please appoint --weights.')
            self.eval(epoch=0, save_score=self.arg.save_score, full_metrics=True)
            self.print_log('Done.\n')


def main():
    parser = get_parser()
    p = parser.parse_args()
    if p.config is not None:
        with open(p.config, 'r') as f:
            default_arg = yaml.load(f, Loader=yaml.SafeLoader)
        key = vars(p).keys()
        for k in default_arg.keys():
            if k not in key:
                print('WRONG ARG:', k)
                assert (k in key)
        parser.set_defaults(**default_arg)
    arg = parser.parse_args()
    init_seed(arg.seed)
    processor = Processor(arg)
    processor.start()


if __name__ == '__main__':
    main()
