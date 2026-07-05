#!/usr/bin/env python
"""Training/eval entry point for the adaptive-window + adaptive-stride
SSNetNav model. Cloned from main_ssnet.py; the dense fixed-window
pipeline there is left untouched as the baseline to compare against.

Key differences from main_ssnet.py:
  - Model returns (logits, back_distance, fwd_distance) instead of
    (logits, st_pred); loss is SSNetNavLoss (model/ssnet_nav.py).
  - eval(..., full_metrics=True) replaces the dense stride=1 frame
    march with a sequential adaptive walk: pos += clamp(fwd_distance
    prediction, min_stride, max_stride). The resulting sparse
    (label, pos, confidence) samples feed the *same*, unmodified
    frames_to_segments()/postprocess5.py pipeline as the baseline.
  - eval(..., full_metrics=False) keeps a cheap dense pass (stride=1
    test feeder) for per-epoch Top-1 monitoring / best-checkpoint
    selection, since that doesn't need the adaptive walk.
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
from typing import List, Optional

from utils import count_params, import_class
from model.ssnet_nav import SSNetNavLoss
from utils import f1, ap, aggregate_mapa
from main_ssnet import frames_to_segments, init_seed, format_duration, str2bool


def _extract_window(dataset, end_pos):
    """Slice+preprocess a window ending at end_pos (inclusive) from
    the feeder's already-loaded, concatenated arrays. Mirrors
    Feeder.__getitem__'s data preparation exactly, without going
    through __getitem__/DataLoader (the adaptive walk visits
    positions that are not known ahead of time, so they cannot come
    from a precomputed Dataset index)."""
    start = end_pos - dataset.window_size + 1
    data_window = dataset.data[start:end_pos + 1]
    data_window = data_window.reshape(-1, 2, 25, 3)
    data_window = data_window @ dataset.rotation_matrix
    data_window = np.transpose(data_window, (3, 0, 2, 1))
    return data_window.astype(np.float32)


def _true_back_distance(labels, end_pos, video_start):
    last_class = labels[end_pos]
    distance = 1
    i = end_pos - 1
    while i >= video_start and labels[i] == last_class:
        distance += 1
        i -= 1
    return distance


def _true_fwd_distance(labels, end_pos, video_end_exclusive, max_stride):
    last_class = labels[end_pos]
    scan_limit = min(video_end_exclusive, end_pos + 1 + max_stride)
    fwd_distance = 0
    i = end_pos + 1
    while i < scan_limit and labels[i] == last_class:
        fwd_distance += 1
        i += 1
    return fwd_distance


def build_true_segments(dataset, skip_label=0):
    """Ground-truth action segments straight from the per-frame label
    array, grouped into runs per source video. This is the exact GT,
    unlike reconstructing it from the (sparsely) visited walk positions
    -- which under-counts boundaries and makes AP look artificially
    high/low. Returns list of [label, global_start, global_end]."""
    segments = []
    for info in dataset.video_infos:
        start = int(info['offset'])
        end = start + int(info['num_frames'])
        labels = dataset.label
        i = start
        while i < end:
            lab = int(labels[i])
            j = i + 1
            while j < end and int(labels[j]) == lab:
                j += 1
            if lab != skip_label:
                segments.append([lab, i, j - 1])
            i = j
    return segments


def _segment_iou(a, b):
    """Temporal IoU of two [label, start, end, ...] segments on their
    [start, end] spans (inclusive frame indices)."""
    inter = max(0, min(a[2], b[2]) - max(a[1], b[1]) + 1)
    union = (a[2] - a[1] + 1) + (b[2] - b[1] + 1) - inter
    return inter / union if union > 0 else 0.0


def temporal_nms(proposals, iou_threshold=0.4):
    """Greedy per-class temporal NMS. proposals: list of
    [label, start, end, conf]. Keeps the highest-confidence proposal
    and suppresses same-class proposals overlapping it above the IoU
    threshold. This is what turns the many overlapping boundary
    proposals emitted along the walk into one clean segment per
    detected action -- the step that AP rewards."""
    order = sorted(proposals, key=lambda p: p[3], reverse=True)
    kept = []
    for p in order:
        if all(
            not (k[0] == p[0] and _segment_iou(p, k) > iou_threshold)
            for k in kept
        ):
            kept.append(list(p))
    return kept


def get_parser():
    parser = argparse.ArgumentParser(description='MS-G3D Navigator (adaptive window + adaptive stride)')

    parser.add_argument('--work-dir', type=str, default='work_dir/ntu/xsub/msg3d_joint_test')
    parser.add_argument('--model_saved_name', default='')
    parser.add_argument(
        '--config',
        default='./config/nturgbd-cross-subject/train_joint_msg3d_ssnet_nav.yaml',
        help='path to the configuration file')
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

    parser.add_argument('--feeder', default='feeders.pku_feeder2.Feeder')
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
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--test-batch-size', type=int, default=256)
    parser.add_argument('--forward-batch-size', type=int, default=16)
    parser.add_argument('--start-epoch', type=int, default=0)
    parser.add_argument('--num-epoch', type=int, default=80)
    parser.add_argument('--weight-decay', type=float, default=0.0005)
    parser.add_argument('--optimizer-states', type=str)
    parser.add_argument('--checkpoint', type=str)
    parser.add_argument('--debug', type=str2bool, default=False)

    # Navigator-specific hyperparameters.
    parser.add_argument('--lambda-back', type=float, default=1.0,
                         help='weight of the back_distance (window) regression loss')
    parser.add_argument('--lambda-fwd', type=float, default=1.0,
                         help='weight of the fwd_distance (stride) regression loss')
    parser.add_argument('--over-weight', type=float, default=2.0,
                         help='extra penalty multiplier when fwd_distance is over-predicted '
                              '(risks overshooting an action boundary)')
    parser.add_argument('--min-stride', type=int, default=4,
                         help='lower clamp for the adaptive-walk step size at inference')
    parser.add_argument('--max-stride', type=int, default=None,
                         help='upper clamp for the adaptive-walk step size at inference; '
                              'defaults to train_feeder_args.window_size if unset')

    return parser


class Processor():
    """Processor for the adaptive-window + adaptive-stride Navigator model."""

    def __init__(self, arg):
        self.arg = arg
        self.save_arg()
        if arg.phase == 'train':
            arg.train_feeder_args['debug'] = arg.train_feeder_args['debug'] or self.arg.debug
            logdir = os.path.join(arg.work_dir, 'trainlogs')
            if not arg.train_feeder_args['debug']:
                if os.path.isdir(logdir):
                    print(f'log_dir {logdir} already exists')
                    if arg.assume_yes:
                        answer = 'y'
                    else:
                        answer = input('delete it? [y]/n:')
                    if answer.lower() in ('y', ''):
                        shutil.rmtree(logdir)
                        print('Dir removed:', logdir)
                    else:
                        print('Dir not removed:', logdir)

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

        self.max_distance = float(self.arg.train_feeder_args.get('window_size', 300))
        self.max_stride_norm = float(
            self.arg.train_feeder_args.get('max_stride')
            or self.arg.train_feeder_args.get('window_size', 300)
        )
        self.min_stride = int(self.arg.min_stride)
        self.max_stride = int(self.arg.max_stride or self.max_distance)

        if self.arg.half:
            self.print_log('*************************************')
            self.print_log('*** Using Half Precision Training ***')
            self.print_log('*************************************')
            self.model, self.optimizer = apex.amp.initialize(
                self.model, self.optimizer, opt_level=f'O{self.arg.amp_opt_level}'
            )

        if type(self.arg.device) is list:
            if len(self.arg.device) > 1:
                self.print_log(f'{len(self.arg.device)} GPUs available, using DataParallel')
                self.model = nn.DataParallel(
                    self.model, device_ids=self.arg.device, output_device=self.output_device
                )

    def load_model(self):
        output_device = self.arg.device[0] if type(self.arg.device) is list else self.arg.device
        self.output_device = output_device
        Model = import_class(self.arg.model)

        shutil.copy2(inspect.getfile(Model), self.arg.work_dir)
        shutil.copy2(os.path.join('.', __file__), self.arg.work_dir)

        self.model = Model(**self.arg.model_args).cuda(output_device)
        self.loss = SSNetNavLoss(
            lambda_back=self.arg.lambda_back,
            lambda_fwd=self.arg.lambda_fwd,
            over_weight=self.arg.over_weight,
        ).cuda(output_device)
        self.print_log(f'Model total number of params: {count_params(self.model)}')

        if self.arg.weights:
            try:
                self.global_step = int(self.arg.weights[:-3].split('-')[-1])
            except Exception:
                self.global_step = 0

            self.print_log(f'Loading weights from {self.arg.weights}')
            weights = torch.load(self.arg.weights)
            weights = OrderedDict(
                [[k.split('module.')[-1], v.cuda(output_device)] for k, v in weights.items()])

            for w in self.arg.ignore_weights:
                if weights.pop(w, None) is not None:
                    self.print_log(f'Sucessfully Remove Weights: {w}')
                else:
                    self.print_log(f'Can Not Remove Weights: {w}')

            try:
                self.model.load_state_dict(weights)
            except RuntimeError:
                state = self.model.state_dict()
                missing = sorted(set(state.keys()).difference(set(weights.keys())))
                unexpected = sorted(set(weights.keys()).difference(set(state.keys())))
                mismatched = sorted([
                    k for k in weights.keys()
                    if k in state and state[k].shape != weights[k].shape
                ])
                self.print_log('Can not find these weights:')
                for d in missing:
                    self.print_log('  ' + d)
                if unexpected:
                    self.print_log('Ignore unexpected weights:')
                    for d in unexpected:
                        self.print_log('  ' + d)
                if mismatched:
                    self.print_log('Ignore shape-mismatched weights:')
                    for d in mismatched:
                        self.print_log(
                            f'  {d}: checkpoint {tuple(weights[d].shape)} != model {tuple(state[d].shape)}'
                        )
                weights = OrderedDict(
                    (k, v) for k, v in weights.items() if k in state and k not in mismatched
                )
                state.update(weights)
                self.model.load_state_dict(state)

    def load_param_groups(self):
        self.param_groups = defaultdict(list)
        for name, params in self.model.named_parameters():
            self.param_groups['other'].append(params)
        self.optim_param_groups = {'other': {'params': self.param_groups['other']}}

    def load_optimizer(self):
        params = list(self.optim_param_groups.values())
        if self.arg.optimizer == 'SGD':
            self.optimizer = optim.SGD(
                params, lr=self.arg.base_lr, momentum=0.9,
                nesterov=self.arg.nesterov, weight_decay=self.arg.weight_decay)
        elif self.arg.optimizer == 'Adam':
            self.optimizer = optim.Adam(
                params, lr=self.arg.base_lr, weight_decay=self.arg.weight_decay)
        else:
            raise ValueError('Unsupported optimizer: {}'.format(self.arg.optimizer))

        if self.arg.checkpoint is not None:
            self.print_log(f'Loading optimizer states from: {self.arg.checkpoint}')
            self.optimizer.load_state_dict(torch.load(self.arg.checkpoint)['optimizer_states'])

    def load_lr_scheduler(self):
        self.lr_scheduler = MultiStepLR(self.optimizer, milestones=self.arg.step, gamma=0.1)
        if self.arg.checkpoint is not None:
            scheduler_states = torch.load(self.arg.checkpoint)['lr_scheduler_states']
            self.lr_scheduler.load_state_dict(scheduler_states)

    def load_data(self):
        Feeder = import_class(self.arg.feeder)
        self.data_loader = dict()

        def worker_seed_fn(worker_id):
            return init_seed(self.arg.seed + worker_id + 1)

        if self.arg.phase == 'train':
            self.train_dataset = Feeder(**self.arg.train_feeder_args)
            self.data_loader['train'] = torch.utils.data.DataLoader(
                dataset=self.train_dataset,
                batch_size=self.arg.batch_size,
                shuffle=True,
                num_workers=self.arg.num_worker,
                drop_last=True,
                worker_init_fn=worker_seed_fn)

        self.test_dataset = Feeder(**self.arg.test_feeder_args)
        self.data_loader['test'] = torch.utils.data.DataLoader(
            dataset=self.test_dataset,
            batch_size=self.arg.test_batch_size,
            shuffle=False,
            num_workers=self.arg.num_worker,
            drop_last=False,
            worker_init_fn=worker_seed_fn)

    def save_arg(self):
        arg_dict = vars(self.arg)
        if not os.path.exists(self.arg.work_dir):
            os.makedirs(self.arg.work_dir)
        with open(os.path.join(self.arg.work_dir, 'config.yaml'), 'w') as f:
            yaml.dump(arg_dict, f)

    def print_time(self):
        localtime = time.asctime(time.localtime(time.time()))
        self.print_log(f'Local current time: {localtime}')

    def print_log(self, s, print_time=True):
        if print_time:
            localtime = time.asctime(time.localtime(time.time()))
            s = f'[ {localtime} ] {s}'
        print(s)
        if self.arg.print_log:
            with open(os.path.join(self.arg.work_dir, 'log.txt'), 'a') as f:
                print(s, file=f)

    def record_time(self):
        self.cur_time = time.time()
        return self.cur_time

    def split_time(self):
        split_time = time.time() - self.cur_time
        self.record_time()
        return split_time

    def synchronize_cuda(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.output_device)

    def save_states(self, epoch, states, out_folder, out_name):
        out_folder_path = os.path.join(self.arg.work_dir, out_folder)
        out_path = os.path.join(out_folder_path, out_name)
        os.makedirs(out_folder_path, exist_ok=True)
        torch.save(states, out_path)

    def save_checkpoint(self, epoch, out_folder='checkpoints'):
        state_dict = {
            'epoch': epoch,
            'optimizer_states': self.optimizer.state_dict(),
            'lr_scheduler_states': self.lr_scheduler.state_dict(),
        }
        checkpoint_name = f'checkpoint-{epoch}-fwbz{self.arg.forward_batch_size}-{int(self.global_step)}.pt'
        self.save_states(epoch, state_dict, out_folder, checkpoint_name)

    def save_weights(self, epoch, out_folder='weights', weights_name=None):
        state_dict = self.model.state_dict()
        weights = OrderedDict([[k.split('module.')[-1], v.cpu()] for k, v in state_dict.items()])
        if weights_name is None:
            weights_name = f'weights-{epoch}-{int(self.global_step)}.pt'
        self.save_states(epoch, weights, out_folder, weights_name)

    def train(self, epoch, save_model=False):
        self.synchronize_cuda()
        epoch_start_time = time.perf_counter()

        self.model.train()
        loader = self.data_loader['train']
        loss_values, cls_values, back_values, fwd_values = [], [], [], []
        self.train_writer.add_scalar('epoch', epoch + 1, self.global_step)
        self.record_time()
        timer = dict(dataloader=0.001, model=0.001, statistics=0.001)

        current_lr = self.optimizer.param_groups[0]['lr']
        self.print_log(f'Training epoch: {epoch + 1}, LR: {current_lr:.4f}')

        process = tqdm(
            loader, desc=f'Eporch {epoch + 1}', dynamic_ncols=False,
            ncols=110, mininterval=1.0, leave=True,
        )
        for batch_idx, batch in enumerate(process):
            if len(batch) != 7:
                raise ValueError(
                    'main_ssnet_nav.py requires the feeder to be built with '
                    'return_fwd_distance=True (expects a 7-tuple batch: '
                    'data, label, distance, total_len, index, endpoint, fwd_distance).'
                )
            data, label, back_distance, total_len, index, endpoint, fwd_distance = batch

            self.global_step += 1

            with torch.no_grad():
                data = data.float().cuda(self.output_device)
                label = label.long().cuda(self.output_device)
                back_distance = back_distance.float().cuda(self.output_device)
                fwd_distance = fwd_distance.float().cuda(self.output_device)

            timer['dataloader'] += self.split_time()

            self.optimizer.zero_grad()
            back_distance_norm = back_distance / self.max_distance
            fwd_distance_norm = fwd_distance / self.max_stride_norm

            real_batch_size = self.arg.forward_batch_size
            splits = len(data) // real_batch_size
            assert len(data) % real_batch_size == 0, \
                'forward-batch-size must be a factor of batch-size!'

            for split_id in range(splits):
                left = split_id * real_batch_size
                right = left + real_batch_size

                batch_data = data[left:right]
                batch_label = label[left:right]
                batch_back_norm = back_distance_norm[left:right]
                batch_fwd_norm = fwd_distance_norm[left:right]

                output, back_pred, fwd_pred = self.model(batch_data)

                mask = (batch_label != 0)
                loss, cls_loss, back_loss, fwd_loss = self.loss(
                    output, back_pred, fwd_pred,
                    batch_label, batch_back_norm, batch_fwd_norm,
                    mask=mask if mask.sum() > 0 else None,
                )

                loss = loss / splits

                if self.arg.half:
                    with apex.amp.scale_loss(loss, self.optimizer) as scaled_loss:
                        scaled_loss.backward()
                else:
                    loss.backward()

                loss_values.append(loss.item())
                cls_values.append(cls_loss.item())
                back_values.append(back_loss.item())
                fwd_values.append(fwd_loss.item())
                timer['model'] += self.split_time()

                process.set_postfix(bs=real_batch_size, loss=f'{loss.item():.4f}')
                _, predict_label = torch.max(output, 1)
                acc = torch.mean((predict_label == batch_label).float())

                self.train_writer.add_scalar('acc', acc.item(), self.global_step)
                self.train_writer.add_scalar('loss', loss.item() * splits, self.global_step)

            self.optimizer.step()
            self.lr = self.optimizer.param_groups[0]['lr']
            self.train_writer.add_scalar('lr', float(self.lr), self.global_step)
            timer['statistics'] += self.split_time()

            del output, back_pred, fwd_pred, loss

        proportion = {
            k: f'{int(round(v * 100 / sum(timer.values()))):02d}%'
            for k, v in timer.items()
        }

        mean_loss = np.mean(loss_values)
        mean_cls = np.mean(cls_values)
        mean_back = np.mean(back_values)
        mean_fwd = np.mean(fwd_values)
        num_splits = self.arg.batch_size // self.arg.forward_batch_size

        self.print_log(
            f'\tMean training loss: {mean_loss:.4f} (BS {self.arg.batch_size}: {mean_loss * num_splits:.4f}).'
        )
        self.print_log(
            f'\tClass loss: {mean_cls:.4f}, Back loss: {mean_back:.4f}, Fwd loss: {mean_fwd:.4f}.'
        )
        self.print_log('\tTime consumption: [Data]{dataloader}, [Network]{model}'.format(**proportion))

        self.lr_scheduler.step()

        if save_model:
            self.save_weights(epoch + 1)
            self.save_checkpoint(epoch + 1)

        self.synchronize_cuda()
        elapsed = time.perf_counter() - epoch_start_time
        self.total_train_time += elapsed
        self.print_log(f'\tTraining epoch time: {format_duration(elapsed)} ({elapsed:.2f}s)')

    def eval_quick(self, epoch, loader_name='test'):
        """Cheap dense pass (stride=1 test feeder, batched) for
        per-epoch Top-1 monitoring / best-checkpoint selection. Does
        not run the adaptive walk."""
        self.model.eval()
        loss_values, score_batches = [], []

        with torch.no_grad():
            process = tqdm(
                self.data_loader[loader_name], desc=f'Eval {loader_name}',
                dynamic_ncols=False, ncols=110, mininterval=1.0, leave=True,
            )
            for batch in process:
                data, label, back_distance, total_len, index, endpoint, fwd_distance = batch
                data = data.float().cuda(self.output_device)
                label = label.long().cuda(self.output_device)
                back_distance = back_distance.float().cuda(self.output_device)
                fwd_distance = fwd_distance.float().cuda(self.output_device)

                back_norm = back_distance / self.max_distance
                fwd_norm = fwd_distance / self.max_stride_norm

                output, back_pred, fwd_pred = self.model(data)
                mask = (label != 0)
                loss, _, _, _ = self.loss(
                    output, back_pred, fwd_pred, label, back_norm, fwd_norm,
                    mask=mask if mask.sum() > 0 else None,
                )
                loss_values.append(loss.item())
                score_batches.append(output.data.cpu().numpy())

        score = np.concatenate(score_batches)
        loss = np.mean(loss_values)
        accuracy = self.data_loader[loader_name].dataset.top_k(score, 1)

        if accuracy > self.best_acc:
            self.best_acc = accuracy
            self.best_acc_epoch = epoch + 1
            self.save_weights(epoch + 1, weights_name='best_weights.pt')
            self.print_log(f'Saved best weights at epoch {epoch + 1}, accuracy: {accuracy:.4f}')

        self.print_log(f'\tMean {loader_name} loss: {loss:.4f}.')
        self.print_log(f'\tTop 1: {100 * accuracy:.2f}%')

        if self.arg.phase == 'train' and not self.arg.debug:
            self.val_writer.add_scalar('loss', loss, self.global_step)
            self.val_writer.add_scalar('acc', accuracy, self.global_step)

    def _report_detection_metrics(self, lst, ground, thresholds,
                                  number_label, f_AP, tag):
        """Compute and log AP / mAP_action / F1 at several IoU
        thresholds plus 2D-AP for one proposal list against the shared
        ground truth. Reuses utils.ap / utils.f1 / utils.aggregate_mapa
        (the same scoring as the baseline). Returns 2D-AP."""
        lst_a = aggregate_mapa(lst, number_label)
        ground_a = aggregate_mapa(ground, number_label)

        self.print_log(f"=== {tag}: {len(lst)} proposals vs {len(ground)} GT ===")
        f_AP.write(f"=== {tag}: {len(lst)} proposals vs {len(ground)} GT ===\n")

        for th in thresholds:
            try:
                ap_score = ap(lst, th, ground) if len(lst) > 0 and len(ground) > 0 else 0.0
            except Exception:
                ap_score = 0.0
            mAP_action = sum([
                ap(lst_a[x + 1], th, ground_a[x + 1])
                for x in range(number_label - 1)
            ]) / (number_label - 1)
            try:
                f1v, tp, fp, fn = f1(lst, th, ground)
            except Exception:
                f1v, tp, fp, fn = 0.0, 0, 0, 0

            self.print_log(
                f"  IoU {th:.2f}:  AP={ap_score:.3f}  mAP={mAP_action:.3f}  "
                f"F1={f1v:.3f}  (TP={tp} FP={fp} FN={fn})"
            )
            f_AP.write(
                f"  IoU {th:.2f}: AP={ap_score:.3f} mAP={mAP_action:.3f} "
                f"F1={f1v:.3f} TP={tp} FP={fp} FN={fn}\n"
            )

        dAP = sum([ap(lst, (ratio + 1) * 0.05, ground) for ratio in range(20)]) / 20 \
            if len(lst) > 0 and len(ground) > 0 else 0.0
        self.print_log(f"  2D-AP: {dAP:.3f}\n")
        f_AP.write(f"  2D-AP: {dAP:.3f}\n\n")
        return dAP

    def eval_adaptive(self, epoch, save_score=False, result_file=None):
        """Full adaptive-stride walk with boundary-aware detection.

        At each visited frame the model emits both a legacy point
        proposal (classify the frame, merge runs afterwards) and a
        boundary proposal -- a full segment localized directly by the
        back_distance / fwd_distance heads -- which is then NMS'd. Both
        are scored against the exact ground truth so the boundary-aware
        detector can be compared head-to-head with the legacy approach
        in a single run."""
        self.synchronize_cuda()
        eval_start_time = time.perf_counter()

        f_r = open(result_file, 'w') if result_file is not None else None
        log_file = os.path.join(self.arg.work_dir, f'eval_epoch{epoch + 1}.txt')
        f_log = open(log_file, 'w')
        AP_log = os.path.join(self.arg.work_dir, f'eval_AP_epoch{epoch + 1}.txt')
        f_AP = open(AP_log, 'w')

        dataset = self.test_dataset
        window_size = dataset.window_size

        # Point proposals (legacy: classify visited frame, merge runs).
        l_p, i_p, c_p = [], [], []
        # Boundary proposals (new: each visited frame proposes a full
        # segment [label, pos-back, pos+fwd, conf]; NMS'd afterwards).
        boundary_proposals = []
        last_idx = None

        back_mae_list, fwd_mae_list = [], []
        l_pointwise, t_pointwise = [], []
        num_steps_total = 0

        with torch.no_grad():
            self.model.eval()
            self.print_log(f'Eval epoch (adaptive walk + boundary proposals): {epoch + 1}')

            for video_idx, info in enumerate(tqdm(dataset.video_infos, desc='Adaptive walk', ncols=110)):
                video_start = int(info['offset'])
                video_end_exclusive = video_start + int(info['num_frames'])

                if video_end_exclusive - video_start < window_size:
                    continue

                pos = video_start + window_size - 1
                while pos < video_end_exclusive:
                    window = _extract_window(dataset, pos)
                    window_t = torch.from_numpy(window).unsqueeze(0).float().cuda(self.output_device)

                    output, back_pred, fwd_pred = self.model(window_t)
                    probs = torch.softmax(output, dim=1)
                    conf, class_pred = probs.max(dim=1)

                    pred_class = class_pred.item()
                    conf_class = conf.item()
                    back_dnorm = back_pred.item() * self.max_distance
                    fwd_dnorm = fwd_pred.item() * self.max_stride_norm

                    true_back = _true_back_distance(dataset.label, pos, video_start)
                    true_fwd = _true_fwd_distance(
                        dataset.label, pos, video_end_exclusive, self.max_stride)
                    true_class = int(dataset.label[pos])

                    back_mae_list.append(abs(back_dnorm - true_back))
                    fwd_mae_list.append(abs(fwd_dnorm - true_fwd))
                    l_pointwise.append(pred_class)
                    t_pointwise.append(true_class)
                    num_steps_total += 1

                    f_log.write(
                        f"Video {video_idx}, pos {pos}, "
                        f"back_pred: {back_dnorm:.1f} (gt {true_back}), "
                        f"fwd_pred: {fwd_dnorm:.1f} (gt {true_fwd}), "
                        f"class_pred: {pred_class} (gt {true_class}), "
                        f"conf: {conf_class:.2f}\n"
                    )

                    # Legacy point proposal.
                    i_p.append(pos)
                    l_p.append(pred_class)
                    c_p.append(conf_class)
                    last_idx = pos

                    # New boundary-aware proposal: the regression heads
                    # directly localize the current action's extent.
                    if pred_class != 0:
                        seg_start = max(video_start, int(round(pos - back_dnorm + 1)))
                        seg_end = min(video_end_exclusive - 1, int(round(pos + fwd_dnorm)))
                        if seg_end < seg_start:
                            seg_end = seg_start
                        boundary_proposals.append(
                            [pred_class, seg_start, seg_end, conf_class]
                        )

                    if f_r is not None:
                        f_r.write(f"{pos},{pred_class},{true_class}\n")

                    step = int(round(fwd_dnorm))
                    step = max(self.min_stride, min(self.max_stride, step))
                    pos += step

        # Exact ground truth straight from the label array (not from the
        # sparsely visited walk positions), so both metrics are scored
        # against the same true segments.
        ground = build_true_segments(dataset, skip_label=0)

        lst_point = frames_to_segments(l_p, i_p, c_p, last_idx, skip_label=0, conf_mode='mean')
        lst_bound = temporal_nms(boundary_proposals, iou_threshold=0.4)

        thresholds = [0.1, 0.3, 0.5, 0.7]
        number_label = 52

        pointwise_acc = (
            float(np.mean([lp == lt for lp, lt in zip(l_pointwise, t_pointwise)]))
            if l_pointwise else 0.0
        )
        mean_back_mae = float(np.mean(back_mae_list)) if back_mae_list else 0.0
        mean_fwd_mae = float(np.mean(fwd_mae_list)) if fwd_mae_list else 0.0

        self.print_log(f"Number of model calls (sum over all videos): {num_steps_total}")
        self.print_log(f"Pointwise accuracy at visited positions: {pointwise_acc:.4f}")
        self.print_log(f"Mean back_distance MAE(px): {mean_back_mae:.4f}")
        self.print_log(f"Mean fwd_distance MAE(px):  {mean_fwd_mae:.4f}")
        self.print_log(f"Total ground-truth segments: {len(ground)}")

        # Score BOTH proposal styles against the same GT so the
        # boundary-aware detector can be compared directly to the legacy
        # frame-merge proposals in a single run.
        point_2dAP = self._report_detection_metrics(
            lst_point, ground, thresholds, number_label, f_AP, tag='POINT (legacy)')
        bound_2dAP = self._report_detection_metrics(
            lst_bound, ground, thresholds, number_label, f_AP, tag='BOUNDARY (NMS)')

        f_AP.write(f"\npoint proposals ({len(lst_point)}): \n{lst_point}\n\n")
        f_AP.write(f"boundary proposals ({len(lst_bound)}): \n{lst_bound}\n\n")
        f_AP.write(f"grounds ({len(ground)}): \n{ground}")

        if self.arg.phase == 'train' and not self.arg.debug:
            self.val_writer.add_scalar('point_2dAP', point_2dAP, self.global_step)
            self.val_writer.add_scalar('boundary_2dAP', bound_2dAP, self.global_step)
            self.val_writer.add_scalar('adaptive_pointwise_acc', pointwise_acc, self.global_step)
            self.val_writer.add_scalar('adaptive_num_calls', num_steps_total, self.global_step)

        if save_score:
            with open(f'{self.arg.work_dir}/epoch{epoch + 1}_adaptive_proposals.pkl', 'wb') as f:
                pickle.dump(
                    {'point': lst_point, 'boundary': lst_bound, 'grounds': ground}, f)

        f_log.close()
        f_AP.close()
        if f_r is not None:
            f_r.close()

        self.synchronize_cuda()
        elapsed = time.perf_counter() - eval_start_time
        self.total_eval_time += elapsed
        self.print_log(f'\tEvaluation time: {format_duration(elapsed)} ({elapsed:.2f}s)')
        torch.cuda.empty_cache()

    def eval(self, epoch, save_score=False, loader_name=['test'], wrong_file=None,
             result_file=None, full_metrics=True):
        if epoch + 1 < self.arg.eval_start:
            return
        if full_metrics:
            self.eval_adaptive(epoch, save_score=save_score, result_file=result_file)
        else:
            self.eval_quick(epoch, loader_name=loader_name[0])

    def start(self):
        if self.arg.phase == 'train':
            self.print_log(f'Parameters:\n{pprint.pformat(vars(self.arg))}\n')
            self.print_log(f'Model total number of params: {count_params(self.model)}')
            self.global_step = self.arg.start_epoch * len(self.data_loader['train']) / self.arg.batch_size

            for epoch in range(self.arg.start_epoch, self.arg.num_epoch):
                save_model = (
                    ((epoch + 1) % self.arg.save_interval == 0)
                    or (epoch + 1 == self.arg.num_epoch)
                )
                self.train(epoch, save_model=save_model)
                should_eval = (
                    (epoch + 1) >= self.arg.eval_start
                    and (
                        (epoch + 1) % self.arg.eval_interval == 0
                        or (epoch + 1) == self.arg.num_epoch
                    )
                )
                if should_eval:
                    self.eval(epoch, save_score=False, loader_name=['test'], full_metrics=False)

            best_weights_path = os.path.join(self.arg.work_dir, 'weights', 'best_weights.pt')
            best_weights = torch.load(best_weights_path, map_location=f'cuda:{self.output_device}')
            if isinstance(self.model, nn.DataParallel):
                best_weights = OrderedDict(
                    (f'module.{key}', value) for key, value in best_weights.items())
            self.model.load_state_dict(best_weights)

            self.print_log(f'Running final adaptive-walk evaluation using best epoch: {self.best_acc_epoch}')
            self.eval(
                self.best_acc_epoch - 1, save_score=self.arg.save_score,
                loader_name=['test'], full_metrics=True
            )

            self.print_log(f'Best accuracy: {self.best_acc}')
            self.print_log(f'Epoch number: {self.best_acc_epoch}')
            self.print_log(f'Model name: {self.arg.work_dir}')
            self.print_log(
                f'Total training time: {format_duration(self.total_train_time)} ({self.total_train_time:.2f}s)')
            self.print_log(
                f'Total evaluation time: {format_duration(self.total_eval_time)} ({self.total_eval_time:.2f}s)')

        elif self.arg.phase == 'test':
            wf = os.path.join(self.arg.work_dir, 'wrong-samples.txt') if not self.arg.test_feeder_args['debug'] else None
            rf = os.path.join(self.arg.work_dir, 'right-samples.txt') if not self.arg.test_feeder_args['debug'] else None

            if self.arg.weights is None:
                raise ValueError('Please appoint --weights.')

            self.print_log(f'Model:   {self.arg.model}')
            self.print_log(f'Weights: {self.arg.weights}')

            self.eval(
                epoch=0, save_score=self.arg.save_score, loader_name=['test'],
                wrong_file=wf, result_file=rf, full_metrics=True
            )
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
