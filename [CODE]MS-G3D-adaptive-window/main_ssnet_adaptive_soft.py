#!/usr/bin/env python
"""
Step 1 driver: soft differentiable adaptive window.

Non-destructive copy of ``main_ssnet_adaptive.py``. Differences:
  * uses ``SSNetSoftLoss`` (adds a length/earliness regularizer),
  * unpacks the 6-tuple returned by ``msg3d_ssnet_adaptive_soft.Model``
    (adds ``effective_length``),
  * passes a scheduled ``teacher_ratio`` (GT -> predicted) into the model
    so the classification loss gradually starts training the SSNet
    distance head through the soft gate.

New CLI / config keys (all optional, sensible defaults):
  --loss-alpha       weight of the Huber boundary-regression loss (1.0)
  --lambda-len       weight of the length/earliness regularizer  (0.02)
  --teacher-epochs   epochs to anneal teacher_ratio from 1 -> 0    (10)

The model's ``window_mode`` ("soft" | "hard") and ``gate_tau`` live in
``model_args`` of the config. Use ``window_mode: hard`` for the faithful
original baseline.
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
from model.ssnet_adaptive_soft_tools import SSNetSoftLoss
from utils import f1, ap, aggregate_mapa

def frames_to_segments(l_p: List[int],
                             i_p: List[int],
                             c_p: Optional[List[float]],
                             last_idx: int,
                             skip_label: int = 0,
                             conf_mode: str = 'mean'):
    """
    Convert sparse per-sample lists into segments.

    Args:
      l_p: list/array of labels (ints)
      i_p: list/array of frame indices corresponding to each label (ints)
      c_p: list/array of confidences (floats) OR None for ground truth
      last_idx: inclusive last frame index of the video
      skip_label: label value to ignore (default 0)
      conf_mode: 'mean' or 'max' to aggregate confidences when c_p is provided

    Returns:
      - If c_p is provided: list of np.array([label, start, end, conf], dtype=float)
      - If c_p is None: list of np.array([label, start, end], dtype=int)
    """
    if not (len(l_p) == len(i_p)):
        raise ValueError("l_p and i_p must have same length")
    if c_p is not None and len(c_p) != len(l_p):
        raise ValueError("c_p must be same length as l_p when provided")

    labels = np.array(l_p, dtype=np.int64)
    idxs = np.array(i_p, dtype=np.int64)
    if c_p is not None:
        confs = np.array(c_p, dtype=float)
    else:
        confs = None

    if labels.size == 0:
        return []

    # sort by index (safety)
    order = np.argsort(idxs)
    labels = labels[order]
    idxs = idxs[order]
    if confs is not None:
        confs = confs[order]

    segments = []
    t = 0
    n = len(labels)

    while t < n:
        lab = int(labels[t])
        # skip background / undesired label
        if lab == skip_label:
            t += 1
            continue

        start_idx = int(idxs[t])
        run_conf = [float(confs[t])] if confs is not None else None

        # merge consecutive same-label sparse samples
        m = t + 1
        while m < n and labels[m] == lab:
            if confs is not None:
                run_conf.append(float(confs[m]))
            m += 1

        # end is one frame before next sample's index, or last_idx
        if m < n:
            end_idx = int(idxs[m]) - 1
        else:
            end_idx = int(last_idx)

        if end_idx < start_idx:
            end_idx = start_idx

        if confs is not None:
            if conf_mode == 'mean':
                seg_conf = float(np.mean(run_conf))
            elif conf_mode == 'max':
                seg_conf = float(np.max(run_conf))
            else:
                raise ValueError("conf_mode must be 'mean' or 'max'")
            segments.append([lab, start_idx, end_idx, seg_conf])
        else:
            segments.append([lab, start_idx, end_idx])

        t = m

    return segments

def init_seed(seed):
    torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def format_duration(seconds):
    seconds = int(round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


def get_parser():
    # parameter priority: command line > config file > default
    parser = argparse.ArgumentParser(description='MS-G3D')

    parser.add_argument(
        '--work-dir',
        type=str,
        # required=True,
        default='work_dir/ntu/xsub/msg3d_joint_test',
        help='the work folder for storing results')
    parser.add_argument('--model_saved_name', default='')
    parser.add_argument(
        '--config',
        default='./config/nturgbd-cross-subject/train_joint_msg3d_ssnet.yaml',
        help='path to the configuration file')
    parser.add_argument(
        '--assume-yes',
        action='store_true',
        help='Say yes to every prompt')

    parser.add_argument(
        '--phase',
        default='train',
        help='must be train or test')
    parser.add_argument(
        '--save-score',
        type=str2bool,
        default=False,
        help='if ture, the classification score will be stored')

    parser.add_argument(
        '--seed',
        type=int,
        default=random.randrange(200),
        help='random seed')
    parser.add_argument(
        '--log-interval',
        type=int,
        default=100,
        help='the interval for printing messages (#iteration)')
    parser.add_argument(
        '--save-interval',
        type=int,
        default=1,
        help='the interval for storing models (#iteration)')
    parser.add_argument(
        '--eval-interval',
        type=int,
        default=1,
        help='the interval for evaluating models (#iteration)')
    parser.add_argument(
        '--eval-start',
        type=int,
        default=1,
        help='The epoch number to start evaluating models')
    parser.add_argument(
        '--print-log',
        type=str2bool,
        default=True,
        help='print logging or not')
    parser.add_argument(
        '--show-topk',
        type=int,
        default=[1, 5],
        nargs='+',
        help='which Top K accuracy will be shown')

    parser.add_argument(
        '--feeder',
        default='feeder.feeder',
        help='data loader will be used')
    parser.add_argument(
        '--num-worker',
        type=int,
        default=os.cpu_count(),
        help='the number of worker for data loader')
    parser.add_argument(
        '--train-feeder-args',
        default=dict(),
        help='the arguments of data loader for training')
    parser.add_argument(
        '--test-feeder-args',
        default=dict(),
        help='the arguments of data loader for test')

    parser.add_argument(
        '--model',
        default=None,
        help='the model will be used')
    parser.add_argument(
        '--model-args',
        type=dict,
        default=dict(),
        help='the arguments of model')
    parser.add_argument(
        '--weights',
        default=None,
        help='the weights for network initialization')
    parser.add_argument(
        '--ignore-weights',
        type=str,
        default=[],
        nargs='+',
        help='the name of weights which will be ignored in the initialization')
    parser.add_argument(
        '--half',
        action='store_true',
        help='Use half-precision (FP16) training')
    parser.add_argument(
        '--amp-opt-level',
        type=int,
        default=1,
        help='NVIDIA Apex AMP optimization level')

    parser.add_argument(
        '--base-lr',
        type=float,
        default=0.01,
        help='initial learning rate')
    parser.add_argument(
        '--step',
        type=int,
        default=[20, 40, 60],
        nargs='+',
        help='the epoch where optimizer reduce the learning rate')
    parser.add_argument(
        '--device',
        type=int,
        default=0,
        nargs='+',
        help='the indexes of GPUs for training or testing')
    parser.add_argument(
        '--optimizer',
        default='SGD',
        help='type of optimizer')
    parser.add_argument(
        '--nesterov',
        type=str2bool,
        default=False,
        help='use nesterov or not')
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='training batch size')
    parser.add_argument(
        '--test-batch-size',
        type=int,
        default=256,
        help='test batch size')
    parser.add_argument(
        '--forward-batch-size',
        type=int,
        default=16,
        help='Batch size during forward pass, must be factor of --batch-size')
    parser.add_argument(
        '--start-epoch',
        type=int,
        default=0,
        help='start training from which epoch')
    parser.add_argument(
        '--num-epoch',
        type=int,
        default=80,
        help='stop training in which epoch')
    parser.add_argument(
        '--weight-decay',
        type=float,
        default=0.0005,
        help='weight decay for optimizer')
    parser.add_argument(
        '--optimizer-states',
        type=str,
        help='path of previously saved optimizer states')
    parser.add_argument(
        '--checkpoint',
        type=str,
        help='path of previously saved training checkpoint')
    parser.add_argument(
        '--debug',
        type=str2bool,
        default=False,
        help='Debug mode; default false')

    # -------- Step 1 (soft adaptive window) extra hyper-parameters --------
    parser.add_argument(
        '--loss-alpha',
        type=float,
        default=1.0,
        help='weight of the Huber boundary-regression loss')
    parser.add_argument(
        '--lambda-len',
        type=float,
        default=0.02,
        help='weight of the length/earliness regularizer')
    parser.add_argument(
        '--teacher-epochs',
        type=int,
        default=10,
        help='epochs to anneal teacher_ratio from 1 -> 0 (0 disables)')

    return parser


class Processor():
    """Processor for Skeleton-based Action Recgnition"""

    def __init__(self, arg):
        self.arg = arg
        self.save_arg()
        if arg.phase == 'train':
            # Added control through the command line
            arg.train_feeder_args['debug'] = arg.train_feeder_args['debug'] or self.arg.debug
            logdir = os.path.join(arg.work_dir, 'trainlogs')
            if not arg.train_feeder_args['debug']:
                # logdir = arg.model_saved_name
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

        self.max_distance = float(
            self.arg.train_feeder_args.get(
                "window_size",
                255,
            )
        )
        if self.max_distance != 255:
            raise ValueError(
                 "SSNet adaptive training requires "
                  "feeder window_size=255.")

        if self.arg.half:
            self.print_log('*************************************')
            self.print_log('*** Using Half Precision Training ***')
            self.print_log('*************************************')
            self.model, self.optimizer = apex.amp.initialize(
                self.model,
                self.optimizer,
                opt_level=f'O{self.arg.amp_opt_level}'
            )
            if self.arg.amp_opt_level != 1:
                self.print_log('[WARN] nn.DataParallel is not yet supported by amp_opt_level != "O1"')

        if type(self.arg.device) is list:
            if len(self.arg.device) > 1:
                self.print_log(f'{len(self.arg.device)} GPUs available, using DataParallel')
                self.model = nn.DataParallel(
                    self.model,
                    device_ids=self.arg.device,
                    output_device=self.output_device
                )

    def load_model(self):
        output_device = self.arg.device[0] if type(
            self.arg.device) is list else self.arg.device
        self.output_device = output_device
        Model = import_class(self.arg.model)

        # Copy model file and main
        shutil.copy2(inspect.getfile(Model), self.arg.work_dir)
        shutil.copy2(os.path.join('.', __file__), self.arg.work_dir)

        self.model = Model(**self.arg.model_args).cuda(output_device)
        self.loss = SSNetSoftLoss(
            alpha=self.arg.loss_alpha,
            lambda_len=self.arg.lambda_len,
        ).cuda(output_device)
        self.print_log(f'Model total number of params: {count_params(self.model)}')
        self.print_log(
            f'Loss: SSNetSoftLoss(alpha={self.arg.loss_alpha}, '
            f'lambda_len={self.arg.lambda_len}), '
            f'teacher_epochs={self.arg.teacher_epochs}'
        )

        if self.arg.weights:
            try:
                self.global_step = int(self.arg.weights[:-3].split('-')[-1])
            except:
                print('Cannot parse global_step from model weights filename')
                self.global_step = 0

            self.print_log(f'Loading weights from {self.arg.weights}')
            if '.pkl' in self.arg.weights:
                with open(self.arg.weights, 'r') as f:
                    weights = pickle.load(f)
            else:
                weights = torch.load(self.arg.weights)

            weights = OrderedDict(
                [[k.split('module.')[-1],
                  v.cuda(output_device)] for k, v in weights.items()])

            for w in self.arg.ignore_weights:
                if weights.pop(w, None) is not None:
                    self.print_log(f'Sucessfully Remove Weights: {w}')
                else:
                    self.print_log(f'Can Not Remove Weights: {w}')

            try:
                self.model.load_state_dict(weights)
            except:
                state = self.model.state_dict()
                diff = list(set(state.keys()).difference(set(weights.keys())))
                self.print_log('Can not find these weights:')
                for d in diff:
                    self.print_log('  ' + d)
                state.update(weights)
                self.model.load_state_dict(state)

    def load_param_groups(self):
        """
        Template function for setting different learning behaviour
        (e.g. LR, weight decay) of different groups of parameters
        """
        self.param_groups = defaultdict(list)

        for name, params in self.model.named_parameters():
            self.param_groups['other'].append(params)

        self.optim_param_groups = {
            'other': {'params': self.param_groups['other']}
        }

    def load_optimizer(self):
        params = list(self.optim_param_groups.values())
        if self.arg.optimizer == 'SGD':
            self.optimizer = optim.SGD(
                params,
                lr=self.arg.base_lr,
                momentum=0.9,
                nesterov=self.arg.nesterov,
                weight_decay=self.arg.weight_decay)
        elif self.arg.optimizer == 'Adam':
            self.optimizer = optim.Adam(
                params,
                lr=self.arg.base_lr,
                weight_decay=self.arg.weight_decay)
        else:
            raise ValueError('Unsupported optimizer: {}'.format(self.arg.optimizer))

        # Load optimizer states if any
        if self.arg.checkpoint is not None:
            self.print_log(f'Loading optimizer states from: {self.arg.checkpoint}')
            self.optimizer.load_state_dict(torch.load(self.arg.checkpoint)['optimizer_states'])
            current_lr = self.optimizer.param_groups[0]['lr']
            self.print_log(f'Starting LR: {current_lr}')
            self.print_log(f'Starting WD1: {self.optimizer.param_groups[0]["weight_decay"]}')
            if len(self.optimizer.param_groups) >= 2:
                self.print_log(f'Starting WD2: {self.optimizer.param_groups[1]["weight_decay"]}')

    def load_lr_scheduler(self):
        self.lr_scheduler = MultiStepLR(self.optimizer, milestones=self.arg.step, gamma=0.1)
        if self.arg.checkpoint is not None:
            scheduler_states = torch.load(self.arg.checkpoint)['lr_scheduler_states']
            self.print_log(f'Loading LR scheduler states from: {self.arg.checkpoint}')
            self.lr_scheduler.load_state_dict(scheduler_states)
            self.print_log(f'Starting last epoch: {scheduler_states["last_epoch"]}')
            self.print_log(f'Loaded milestones: {scheduler_states["last_epoch"]}')

    def load_data(self):
        Feeder = import_class(self.arg.feeder)
        self.data_loader = dict()

        def worker_seed_fn(worker_id):
            # give workers different seeds
            return init_seed(self.arg.seed + worker_id + 1)

        if self.arg.phase == 'train':
            self.data_loader['train'] = torch.utils.data.DataLoader(
                dataset=Feeder(**self.arg.train_feeder_args),
                batch_size=self.arg.batch_size,
                shuffle=True,
                num_workers=self.arg.num_worker,
                drop_last=True,
                worker_init_fn=worker_seed_fn)

        self.data_loader['test'] = torch.utils.data.DataLoader(
            dataset=Feeder(**self.arg.test_feeder_args),
            batch_size=self.arg.test_batch_size,
            shuffle=False,
            num_workers=self.arg.num_worker,
            drop_last=False,
            worker_init_fn=worker_seed_fn)

    def save_arg(self):
        # save arg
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

    def save_weights(
        self,
        epoch,
        out_folder='weights',
        weights_name=None
    ):
        state_dict = self.model.state_dict()
        weights = OrderedDict([
            [k.split('module.')[-1], v.cpu()]
            for k, v in state_dict.items()
        ])

        if weights_name is None:
            weights_name = f'weights-{epoch}-{int(self.global_step)}.pt'

        self.save_states(epoch, weights, out_folder, weights_name)

    def teacher_ratio_for_epoch(self, epoch):
        """Anneal teacher_ratio linearly from 1.0 to 0.0."""
        if self.arg.teacher_epochs and self.arg.teacher_epochs > 0:
            return max(0.0, 1.0 - float(epoch) / float(self.arg.teacher_epochs))
        return 0.0

    def train(self, epoch, save_model=False):
        self.synchronize_cuda()
        epoch_start_time = time.perf_counter()

        self.model.train()
        loader = self.data_loader['train']
        loss_values, cls_values, reg_values, len_values = [], [], [], []
        self.train_writer.add_scalar('epoch', epoch + 1, self.global_step)
        self.record_time()
        timer = dict(dataloader=0.001, model=0.001, statistics=0.001)

        teacher_ratio = self.teacher_ratio_for_epoch(epoch)

        current_lr = self.optimizer.param_groups[0]['lr']
        self.print_log(
            f'Training epoch: {epoch + 1}, LR: {current_lr:.4f}, '
            f'teacher_ratio: {teacher_ratio:.3f}'
        )

        log_file = os.path.join(self.arg.work_dir, f'train_epoch{epoch + 1}.txt')
        f_log = open(log_file, 'w')

        process = tqdm(
            loader,
            desc=f'Eporch {epoch + 1}',
            dynamic_ncols=False,
            ncols=110,
            mininterval=1.0,
            leave=True,
        )
        for batch_idx, (data, label, distance, total_len, index) in enumerate(process):
            self.global_step += 1

            with torch.no_grad():
                data = data.float().cuda(self.output_device)
                label = label.long().cuda(self.output_device)
                distance = distance.float().cuda(self.output_device)

            timer['dataloader'] += self.split_time()

            self.optimizer.zero_grad()
            distance_norm = distance.float() / self.max_distance

            # Gradient accumulation for smaller forward batches.
            real_batch_size = self.arg.forward_batch_size
            splits = len(data) // real_batch_size
            assert len(data) % real_batch_size == 0, \
                'forward-batch-size must be a factor of batch-size!'

            for split_id in range(splits):
                left = split_id * real_batch_size
                right = left + real_batch_size

                batch_data = data[left:right]
                batch_label = label[left:right]
                batch_distance = distance[left:right]
                batch_distance_norm = distance_norm[left:right]
                batch_total_len = total_len[left:right]

                (
                    output,
                    s_pred,
                    selected_scale,
                    layer_index,
                    ssnet_layer_features,
                    effective_length,
                ) = self.model(
                    batch_data,
                    selection_distance=batch_distance,
                    teacher_ratio=teacher_ratio,
                )

                # Light debug logging for distance/class predictions.
                for j in range(batch_data.size(0)):
                    pred_dist_norm = s_pred[j].item()
                    pred_dist_frames = (
                        pred_dist_norm * self.max_distance
                    )
                    true_dist = batch_distance[j].item()
                    pred_class = output[j].argmax().item()
                    true_class = batch_label[j].item()
                    f_log.write(
                        f"Batch {batch_idx}, "
                        f"Split {split_id}, "
                        f"Sample {j}, "
                        f"s_pred_norm: {pred_dist_norm:.4f}, "
                        f"s_pred_frames: {pred_dist_frames:.0f}, "
                        f"s_gt_frames: {true_dist:.0f}, "
                        f"selected_scale: {selected_scale[j].item()}, "
                        f"selected_layer: {layer_index[j].item() + 1}, "
                        f"eff_len: {effective_length[j].item():.3f}, "
                        f"T: {batch_total_len[j].item()}, "
                        f"class_pred: {pred_class}, "
                        f"class_gt: {true_class}\n"
                    )

                regression_mask = batch_label != 0
                loss, cls_loss, reg_loss, len_loss = self.loss(
                    logits=output,
                    distance_pred=s_pred,
                    class_labels=batch_label,
                    distance_targets=batch_distance_norm,
                    effective_length=effective_length,
                    mask=regression_mask,
                )

                loss = loss / splits

                if self.arg.half:
                    with apex.amp.scale_loss(loss, self.optimizer) as scaled_loss:
                        scaled_loss.backward()
                else:
                    loss.backward()

                loss_values.append(loss.item())
                cls_values.append(cls_loss.item())
                reg_values.append(reg_loss.item())
                len_values.append(len_loss.item())
                timer['model'] += self.split_time()

                process.set_postfix(bs=real_batch_size, loss=f'{loss.item():.4f}')
                _, predict_label = torch.max(output, 1)
                acc = torch.mean((predict_label == batch_label).float())

                self.train_writer.add_scalar('acc', acc, self.global_step)
                self.train_writer.add_scalar('loss', loss.item() * splits, self.global_step)

            self.optimizer.step()

            self.lr = self.optimizer.param_groups[0]['lr']
            self.train_writer.add_scalar('lr', self.lr, self.global_step)
            timer['statistics'] += self.split_time()

            del output
            del s_pred
            del loss

        f_log.close()

        proportion = {
            k: f'{int(round(v * 100 / sum(timer.values()))):02d}%'
            for k, v in timer.items()
        }

        mean_loss = np.mean(loss_values)
        mean_cls = np.mean(cls_values)
        mean_reg = np.mean(reg_values)
        mean_len = np.mean(len_values)
        num_splits = self.arg.batch_size // self.arg.forward_batch_size

        self.print_log(
            f'\tMean training loss: {mean_loss:.4f} '
            f'(BS {self.arg.batch_size}: {mean_loss * num_splits:.4f}).'
        )
        self.print_log(
            f'\tClass loss: {mean_cls:.4f}, Reg loss: {mean_reg:.4f}, '
            f'Len loss: {mean_len:.4f}.'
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
        self.print_log(
            f'\tTotal training time: {format_duration(self.total_train_time)} '
            f'({self.total_train_time:.2f}s)'
        )

    def eval(self, epoch, save_score=False, loader_name=['test'], wrong_file=None,
             result_file=None, full_metrics=True):
        """
        Evaluation mode.

        full_metrics=False:
            Only computes test loss and Top-K accuracy.
        full_metrics=True:
            Computes test loss, Top-K accuracy, AP, mAP, F1, 2D-AP,
            and regression metrics.
        """
        if epoch + 1 < self.arg.eval_start:
            return

        self.synchronize_cuda()
        eval_start_time = time.perf_counter()

        f_w = open(wrong_file, 'w') if wrong_file is not None else None
        f_r = open(result_file, 'w') if result_file is not None else None
        f_log = None
        f_AP = None

        if full_metrics:
            log_file = os.path.join(self.arg.work_dir, f'eval_epoch{epoch + 1}.txt')
            f_log = open(log_file, 'w')

            AP_log = os.path.join(self.arg.work_dir, f'eval_AP_epoch{epoch + 1}.txt')
            f_AP = open(AP_log, 'w')

        with torch.no_grad():
            self.model = self.model.cuda(self.output_device)
            self.model.eval()
            self.print_log(f'Eval epoch: {epoch + 1}')

            for ln in loader_name:
                loss_values = []
                score_batches = []
                mse_list = []
                mae_list = []
                len_eval_list = []

                l_p, i_p, c_p = [], [], []
                l_t, i_t = [], []
                last_idx = None

                process = tqdm(
                    self.data_loader[ln],
                    desc=f'Eval {ln}',
                    dynamic_ncols=False,
                    ncols=110,
                    mininterval=1.0,
                    leave=True,
                )

                for batch_idx, (data, label, distance, total_len, index) in enumerate(process):
                    B = data.size(0)
                    data = data.float().cuda(self.output_device)
                    label = label.long().cuda(self.output_device)
                    distance = distance.float().cuda(self.output_device)
                    distance_norm = distance.float() / self.max_distance

                    (
                        output,
                        s_pred,
                        selected_scale,
                        layer_index,
                        ssnet_layer_features,
                        effective_length,
                    ) = self.model(
                        data,
                        selection_distance=None,
                    )
                    predicted_distance = (
                        s_pred.squeeze(1) * self.max_distance
                    )

                    if full_metrics:
                        probs = torch.softmax(output, dim=1)
                        conf, class_pred = probs.max(dim=1)

                        for i in range(B):
                            idx = (
                                index[i].item()
                                + int(self.max_distance)
                                - 1
                            )
                            pred_dist_norm = s_pred[i].item()
                            pred_dist_frames = (
                                predicted_distance[i].item()
                            )
                            true_dist = distance[i].item()
                            pred_class = class_pred[i].item()
                            conf_class = conf[i].item()
                            true_class = label[i].item()

                            f_log.write(
                                f"Batch {batch_idx}, "
                                f"Sample {idx}, "
                                f"s_pred_norm: {pred_dist_norm:.4f}, "
                                f"s_pred_frames: {pred_dist_frames:.0f}, "
                                f"s_gt_frames: {true_dist:.0f}, "
                                f"selected_scale: {selected_scale[i].item()}, "
                                f"selected_layer: {layer_index[i].item() + 1}, "
                                f"eff_len: {effective_length[i].item():.3f}, "
                                f"T: {total_len[i].item()}, "
                                f"class_pred: {pred_class}, "
                                f"class_gt: {true_class}, "
                                f"conf: {conf_class:.2f}\n"
                            )

                            i_p.append(idx)
                            l_p.append(pred_class)
                            c_p.append(conf_class)
                            last_idx = idx
                            i_t.append(idx)
                            l_t.append(true_class)

                    regression_mask = label != 0
                    loss, cls_loss, reg_loss, len_loss = self.loss(
                        logits=output,
                        distance_pred=s_pred,
                        class_labels=label,
                        distance_targets=distance_norm,
                        effective_length=effective_length,
                        mask=regression_mask,
                    )

                    score_batches.append(output.data.cpu().numpy())
                    loss_values.append(loss.item())
                    len_eval_list.append(effective_length.mean().item())

                    _, predict_label = torch.max(output.data, 1)

                    if wrong_file is not None or result_file is not None:
                        predict = list(predict_label.cpu().numpy())
                        true = list(label.data.cpu().numpy())
                        for i, x in enumerate(predict):
                            if result_file is not None:
                                f_r.write(str(x) + ',' + str(true[i]) + '\n')
                            if x != true[i] and wrong_file is not None:
                                f_w.write(str(index[i]) + ',' + str(x) + ',' + str(true[i]) + '\n')

                    if full_metrics:
                        batch_mse = torch.mean(
                            (predicted_distance - distance) ** 2
                        ).item()
                        batch_mae = torch.mean(
                            torch.abs(predicted_distance - distance)
                        ).item()
                        mse_list.append(batch_mse)
                        mae_list.append(batch_mae)

                score = np.concatenate(score_batches)
                loss = np.mean(loss_values)
                accuracy = self.data_loader[ln].dataset.top_k(score, 1)

                if accuracy > self.best_acc:
                    self.best_acc = accuracy
                    self.best_acc_epoch = epoch + 1
                    self.save_weights(
                        epoch + 1,
                        weights_name='best_weights.pt'
                    )
                    self.print_log(
                        f'Saved best weights at epoch {epoch + 1}, '
                        f'accuracy: {accuracy:.4f}')

                print('Accuracy: ', accuracy, ' model: ', self.arg.work_dir)

                if self.arg.phase == 'train' and not self.arg.debug:
                    self.val_writer.add_scalar('loss', loss, self.global_step)
                    self.val_writer.add_scalar('acc', accuracy, self.global_step)

                score_dict = dict(zip(self.data_loader[ln].dataset.sample_name, score))

                self.print_log(
                    f'\tMean {ln} loss of {len(self.data_loader[ln])} batches: '
                    f'{np.mean(loss_values)}.'
                )
                if len(len_eval_list) > 0:
                    self.print_log(
                        f'\tMean effective context length (norm): '
                        f'{np.mean(len_eval_list):.4f}'
                    )
                for k in self.arg.show_topk:
                    self.print_log(f'\tTop {k}: {100 * self.data_loader[ln].dataset.top_k(score, k):.2f}%')

                if full_metrics:
                    lst = frames_to_segments(l_p, i_p, c_p, last_idx, skip_label=0, conf_mode='mean')
                    ground = frames_to_segments(l_t, i_t, None, last_idx, skip_label=0, conf_mode='mean')

                    thresholds = [0.1, 0.3, 0.5, 0.7]
                    number_label = 52
                    ap_list, mAP_list, F1_list = [], [], []
                    TP_list, FN_list, FP_list = [], [], []

                    f_AP.write(f"Evaluation for video / epoch ... last_idx={last_idx}\n")
                    f_AP.write(f"Total proposals: {len(lst)}, Total ground: {len(ground)}\n\n")

                    lst_a = aggregate_mapa(lst, number_label)
                    ground_a = aggregate_mapa(ground, number_label)

                    for th in thresholds:
                        try:
                            ap_score = ap(lst, th, ground) if len(lst) > 0 and len(ground) > 0 else 0.0
                        except Exception as e:
                            ap_score = 0.0
                            f_AP.write(f"Warning: AP computation failed at th={th}: {e}\n")

                        mAP_action = sum([
                            ap(lst_a[x + 1], th, ground_a[x + 1])
                            for x in range(number_label - 1)
                        ]) / (number_label - 1)

                        try:
                            f1_score, TP, FP, FN = f1(lst, th, ground)
                        except Exception:
                            f1_score, TP, FP, FN = 0.0, 0, 0, 0

                        ap_list.append(ap_score)
                        mAP_list.append(mAP_action)
                        F1_list.append(f1_score)
                        TP_list.append(TP)
                        FP_list.append(FP)
                        FN_list.append(FN)

                    epoch_mse = np.mean(mse_list) if len(mse_list) > 0 else 0.0
                    epoch_rmse = np.sqrt(epoch_mse)
                    epoch_mae = np.mean(mae_list) if len(mae_list) > 0 else 0.0

                    dAP = sum([
                        ap(lst, (ratio + 1) * 0.05, ground)
                        for ratio in range(20)
                    ]) / 20

                    self.print_log("=== FINAL AP / mAP / F1 summary by IoU threshold ===")
                    self.print_log(f"2D-AP: {dAP:.3f}")

                    for th, apv, map_a, f1v, tp, fp, fn in zip(
                        thresholds, ap_list, mAP_list, F1_list, TP_list, FP_list, FN_list
                    ):
                        self.print_log(f"Threshold {th:.2f}:")
                        self.print_log(f"\tAP Score:      {apv:.3f}")
                        self.print_log(f"\tmAP_action:    {map_a:.3f}")
                        self.print_log(f"\tF1 Score:      {f1v:.3f}")
                        self.print_log("\tConfusion matrix:")
                        self.print_log(f"\t\t[{tp:>6}  {fn:>6}]")
                        self.print_log(f"\t\t[{fp:>6}  {0:>6}]\n")

                    f_AP.write("=== FINAL AP / mAP / F1 summary by IoU threshold ===\n")
                    f_AP.write(f"2D-AP: {dAP}\n")

                    for th, apv, map_a, f1v, tp, fp, fn in zip(
                        thresholds, ap_list, mAP_list, F1_list, TP_list, FP_list, FN_list
                    ):
                        f_AP.write(
                            f"Threshold {th:.2f}:\n"
                            f"  AP:  {apv:.3f}\n"
                            f"  mAP_action: {map_a:.3f}\n"
                            f"  F1: {f1v:.3f}\n"
                            f"  Confusion matrix:\n"
                            f"   [{tp:>6}  {fn:>6}]\n"
                            f"   [{fp:>6}    0]\n\n"
                        )

                    f_AP.write(f"proposals: \n{lst}\n\n")
                    f_AP.write(f"grounds: \n{ground}")

                    self.print_log(f'\tRegression MSE(px):  {epoch_mse:.4f}')
                    self.print_log(f'\tRegression RMSE(px): {epoch_rmse:.4f}')
                    self.print_log(f'\tRegression MAE(px):  {epoch_mae:.4f}\n\n')

                    if self.arg.phase == 'train' and not self.arg.debug:
                        self.val_writer.add_scalar('regression_mse', epoch_mse, self.global_step)
                        self.val_writer.add_scalar('regression_rmse', epoch_rmse, self.global_step)
                        self.val_writer.add_scalar('regression_mae', epoch_mae, self.global_step)

                if save_score:
                    with open('{}/epoch{}_{}_score.pkl'.format(self.arg.work_dir, epoch + 1, ln), 'wb') as f:
                        pickle.dump(score_dict, f)

        if f_w is not None:
            f_w.close()
        if f_r is not None:
            f_r.close()
        if f_log is not None:
            f_log.close()
        if f_AP is not None:
            f_AP.close()

        self.synchronize_cuda()
        elapsed = time.perf_counter() - eval_start_time
        self.total_eval_time += elapsed
        self.print_log(f'\tEvaluation time: {format_duration(elapsed)} ({elapsed:.2f}s)')
        self.print_log(
            f'\tTotal evaluation time: {format_duration(self.total_eval_time)} '
            f'({self.total_eval_time:.2f}s)'
        )

        torch.cuda.empty_cache()

    def start(self):
        if self.arg.phase == 'train':
            self.print_log(f'Parameters:\n{pprint.pformat(vars(self.arg))}\n')
            self.print_log(f'Model total number of params: {count_params(self.model)}')
            self.global_step = self.arg.start_epoch * len(self.data_loader['train']) / self.arg.batch_size

            last_epoch = self.arg.num_epoch - 1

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
                    self.eval(
                        epoch, save_score=False,loader_name=['test'],full_metrics=False
                    )
            best_weights_path = os.path.join(
                self.arg.work_dir, 'weights', 'best_weights.pt')

            best_weights = torch.load(
                best_weights_path, map_location=f'cuda:{self.output_device}')

            if isinstance(self.model, nn.DataParallel):
                best_weights = OrderedDict(
                    (f'module.{key}', value)
                    for key, value in best_weights.items()
                )

            self.model.load_state_dict(best_weights)
            self.print_log(
                f'Running final evaluation using best epoch: '
                f'{self.best_acc_epoch}')

            self.eval(
                self.best_acc_epoch - 1,
                save_score=self.arg.save_score,
                loader_name=['test'],
                full_metrics=True
            )

            num_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            self.print_log(f'Best accuracy: {self.best_acc}')
            self.print_log(f'Epoch number: {self.best_acc_epoch}')
            self.print_log(f'Model name: {self.arg.work_dir}')
            self.print_log(f'Model total number of params: {num_params}')
            self.print_log(f'Weight decay: {self.arg.weight_decay}')
            self.print_log(f'Base LR: {self.arg.base_lr}')
            self.print_log(f'Batch Size: {self.arg.batch_size}')
            self.print_log(f'Forward Batch Size: {self.arg.forward_batch_size}')
            self.print_log(f'Test Batch Size: {self.arg.test_batch_size}')
            self.print_log(
                f'Total training time: {format_duration(self.total_train_time)} '
                f'({self.total_train_time:.2f}s)'
            )
            self.print_log(
                f'Total evaluation time: {format_duration(self.total_eval_time)} '
                f'({self.total_eval_time:.2f}s)'
            )
            total_runtime = self.total_train_time + self.total_eval_time
            self.print_log(f'Total train + eval time: {format_duration(total_runtime)} ({total_runtime:.2f}s)')

        elif self.arg.phase == 'test':
            if not self.arg.test_feeder_args['debug']:
                wf = os.path.join(self.arg.work_dir, 'wrong-samples.txt')
                rf = os.path.join(self.arg.work_dir, 'right-samples.txt')
            else:
                wf = rf = None

            if self.arg.weights is None:
                raise ValueError('Please appoint --weights.')

            self.print_log(f'Model:   {self.arg.model}')
            self.print_log(f'Weights: {self.arg.weights}')

            self.eval(
                epoch=0,
                save_score=self.arg.save_score,
                loader_name=['test'],
                wrong_file=wf,
                result_file=rf,
                full_metrics=True
            )

            self.print_log('Done.\n')
            self.print_log(
                f'Total evaluation time: {format_duration(self.total_eval_time)} '
                f'({self.total_eval_time:.2f}s)'
            )


def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def main():
    parser = get_parser()

    # load arg form config file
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
