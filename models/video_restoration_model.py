import importlib
import torch
import torch.nn.functional as F
from collections import OrderedDict
from copy import deepcopy
from os import path as osp
from tqdm import tqdm
from torch.nn.parallel import DataParallel, DistributedDataParallel
from basicsr.utils.dist_util import get_dist_info
from basicsr.models.base_model import BaseModel
from basicsr.utils import get_root_logger, imwrite, tensor2img
from importlib import import_module
import basicsr.loss as loss
import numpy as np
import matplotlib.pyplot as plt

import json

def create_video_model(opt):
    module = import_module('basicsr.models.archs.' + opt['model'].lower())
    model = module.make_model(opt)
    return model

metric_module = importlib.import_module('basicsr.metrics')

class VideoRestorationModel(BaseModel):
    def __init__(self, opt):
        super(VideoRestorationModel, self).__init__(opt)
        self.net_g = create_video_model(opt)
        self.net_g = self.model_to_device(self.net_g)
        self.n_sequence = opt['n_sequence']
        self.use_recurrent_output = opt.get('use_recurrent_output', False)
        train_cfg = opt.get('train', {})
        self.temporal_loss_weight = float(train_cfg.get('temporal_loss_weight', 0.0))
        self.fft_loss_weight = float(train_cfg.get('fft_loss_weight', 0.0))
        self.grad_loss_weight = float(train_cfg.get('grad_loss_weight', 0.0))
        self.align_loss_weight = float(train_cfg.get('align_loss_weight', 0.0))
        self.grad_clip_norm = float(train_cfg.get('grad_clip_norm', 1.0))
        load_path = self.opt['path'].get('pretrain_network_g', None)
        if load_path is not None:
            self.load_network(self.net_g, load_path,
                              self.opt['path'].get('strict_load_g', True), param_key=self.opt['path'].get('param_key', 'params'))
            print("load_model", load_path)
        if self.is_train:
            self.init_training_settings()
        self.loss = loss.L1BaseLoss()
        self.scaler = torch.cuda.amp.GradScaler()

    def init_training_settings(self):
        self.net_g.train()
        # set up optimizers and schedulers
        self.setup_optimizers()
        self.setup_schedulers()
        
    def model_to_device(self, net):
        net = net.to(self.device)
        if self.opt['dist']:
            net = DistributedDataParallel(
                net,
                device_ids=[torch.cuda.current_device()],
                find_unused_parameters=False)
        elif self.opt['num_gpu'] > 1:
            net = DataParallel(net)
        return net

    def setup_optimizers(self):
        train_opt = self.opt['train']
        optim_params = []
        for k, v in self.net_g.named_parameters():
            if v.requires_grad:
                optim_params.append(v)
            else:
                logger = get_root_logger()
                logger.warning(f'Params {k} will not be optimized.')
        train_opt['optim_g'].pop('type')
        self.optimizer_g = torch.optim.AdamW([{'params': optim_params}],
                                            **train_opt['optim_g'])
        self.optimizers.append(self.optimizer_g)
    
    # method to feed the data to the model.
    def feed_data(self, data):
        lq, gt, _, _ = data
        self.lq = lq.to(self.device).half()
        self.gt = gt.to(self.device)

    @staticmethod
    def _compute_fft_loss(pred, target):
        # Run 2D real FFT in FP32 to avoid cuFFT FP16 non-power-of-two restrictions
        with torch.cuda.amp.autocast(enabled=False):
            pf = torch.fft.rfft2(pred.float(), norm='ortho')
            tf = torch.fft.rfft2(target.float(), norm='ortho')
            return F.l1_loss(torch.view_as_real(pf), torch.view_as_real(tf))

    @staticmethod
    def _compute_multiscale_grad_loss(pred, target):
        with torch.cuda.amp.autocast(enabled=False):
            p, t = pred.float(), target.float()
            loss_val = 0.0
            for s in range(3):
                if s > 0:
                    p = F.avg_pool2d(p, 2)
                    t = F.avg_pool2d(t, 2)
                p_dx = p[..., :, 1:] - p[..., :, :-1]
                t_dx = t[..., :, 1:] - t[..., :, :-1]
                p_dy = p[..., 1:, :] - p[..., :-1, :]
                t_dy = t[..., 1:, :] - t[..., :-1, :]
                loss_val = loss_val + 0.5 * (F.l1_loss(p_dx, t_dx) + F.l1_loss(p_dy, t_dy))
            return loss_val / 3.0

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        with torch.cuda.amp.autocast():
            loss_dict = OrderedDict()
            loss_dict['l_pix'] = 0
            if self.temporal_loss_weight > 0:
                loss_dict['l_temp'] = 0
            if self.fft_loss_weight > 0:
                loss_dict['l_fft'] = 0
            if self.grad_loss_weight > 0:
                loss_dict['l_grad'] = 0
            if self.align_loss_weight > 0:
                loss_dict['l_align'] = 0

            frame_num = self.lq.shape[1]
            k_cache, v_cache = None, None
            prev_out = None
            prev_conf = None
            prev_gt = None
            align_steps = 0
            for j in range(frame_num):
                target_g_images = self.gt[:, j, :, :, :]
                current_input = self.lq[:, j, :, :, :].unsqueeze(1)
                if j == 0:
                    pre_input = current_input
                elif self.use_recurrent_output:
                    # Detach recurrent image/conf inputs to prevent 5-step flow BPTT divergence
                    pre_input = prev_out.detach().clamp(0.0, 1.0).to(current_input.dtype).unsqueeze(1)
                else:
                    pre_input = self.lq[:, j - 1, :, :, :].unsqueeze(1)

                input = torch.concat([pre_input, current_input], dim=1)
                (out_g, k_cache, v_cache, next_conf, aligned_prev) = self.net_g(
                    input, k_cache, v_cache, prev_conf=prev_conf, return_aligned=True
                )
                prev_conf = next_conf.detach() if next_conf is not None else None

                l_pix = self.loss(out_g, target_g_images)
                loss_dict['l_pix'] += l_pix

                if self.align_loss_weight > 0 and j > 0 and aligned_prev is not None:
                    loss_dict['l_align'] += self.loss(aligned_prev, target_g_images)
                    align_steps += 1

                if self.fft_loss_weight > 0:
                    loss_dict['l_fft'] += self._compute_fft_loss(out_g, target_g_images)

                if self.grad_loss_weight > 0:
                    loss_dict['l_grad'] += self._compute_multiscale_grad_loss(out_g, target_g_images)

                if self.temporal_loss_weight > 0 and j > 0:
                    l_temp = self.loss(out_g - prev_out, target_g_images - prev_gt)
                    loss_dict['l_temp'] += l_temp

                prev_out = out_g
                prev_gt = target_g_images

        # normalize w.r.t. total frames seen.
        loss_dict['l_pix'] /= frame_num
        l_total = loss_dict['l_pix']
        if self.align_loss_weight > 0 and align_steps > 0:
            loss_dict['l_align'] /= align_steps
            l_total = l_total + self.align_loss_weight * loss_dict['l_align']
        if self.fft_loss_weight > 0:
            loss_dict['l_fft'] /= frame_num
            l_total = l_total + self.fft_loss_weight * loss_dict['l_fft']
        if self.grad_loss_weight > 0:
            loss_dict['l_grad'] /= frame_num
            l_total = l_total + self.grad_loss_weight * loss_dict['l_grad']
        if self.temporal_loss_weight > 0 and frame_num > 1:
            loss_dict['l_temp'] /= (frame_num - 1)
            l_total = l_total + self.temporal_loss_weight * loss_dict['l_temp']
        l_total = l_total + 0 * sum(p.sum() for p in self.net_g.parameters())

        self.scaler.scale(l_total).backward()
        self.scaler.unscale_(self.optimizer_g)
        if self.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), self.grad_clip_norm)
        self.scaler.step(self.optimizer_g)
        self.scaler.update()
        self.log_dict = self.reduce_loss_dict(loss_dict)

    def test(self):
        self.net_g.eval()
        torch.cuda.empty_cache()
        tile = self.opt.get('val', {}).get('tile', 0)
        tile_overlap = self.opt.get('val', {}).get('tile_overlap', 32)
        with torch.no_grad():
            self.outputs_list = []
            self.gt_lists = []
            self.lq_lists = []
            frame_num = self.lq.shape[1]
            if tile and tile > 0:
                self._test_tiled(frame_num, tile, tile_overlap)
            else:
                k_cache, v_cache = None, None
                prev_out = None
                prev_conf = None
                for j in range(frame_num):
                    target_g_images = self.gt[:, j, :, :, :]
                    current_input = self.lq[:, j, :, :, :].unsqueeze(1)
                    if j == 0:
                        pre_input = current_input
                    elif self.use_recurrent_output:
                        pre_input = prev_out.clamp(0.0, 1.0).to(current_input.dtype).unsqueeze(1)
                    else:
                        pre_input = self.lq[:, j - 1, :, :, :].unsqueeze(1)
                    input = torch.concat([pre_input, current_input], dim=1)
                    out_g, k_cache, v_cache, next_conf = self.net_g(
                        input.float(), k_cache, v_cache, prev_conf=prev_conf, return_conf=True
                    )
                    prev_out = out_g.detach()
                    prev_conf = next_conf.detach() if next_conf is not None else None
                    self.outputs_list.append(out_g.detach().cpu())
                    self.gt_lists.append(target_g_images.detach().cpu())
                    self.lq_lists.append(self.lq[:, j, :, :, :].detach().cpu())
        torch.cuda.empty_cache()
        self.net_g.train()

    def _test_tiled(self, frame_num, tile, tile_overlap, img_multiple_of=8):
        b, _, c, height, width = self.lq.shape
        padh = (img_multiple_of - height % img_multiple_of) % img_multiple_of
        padw = (img_multiple_of - width % img_multiple_of) % img_multiple_of
        tile = min(tile, height + padh, width + padw)
        stride = max(1, tile - tile_overlap)
        h_idx_list = list(range(0, height + padh - tile, stride)) + [height + padh - tile]
        w_idx_list = list(range(0, width + padw - tile, stride)) + [width + padw - tile]

        prev_k_dict, prev_v_dict = None, None
        prev_restored = None
        prev_conf_full = None
        for j in range(frame_num):
            curr = self.lq[:, j, :, :, :].float()
            if j == 0:
                prev = curr
            elif self.use_recurrent_output:
                prev = prev_restored.to(self.device)
            else:
                prev = self.lq[:, j - 1, :, :, :].float()
            curr_pad = F.pad(curr, (0, padw, 0, padh), mode='reflect')
            prev_pad = F.pad(prev, (0, padw, 0, padh), mode='reflect')
            conf_pad = (
                F.pad(prev_conf_full.to(self.device), (0, padw, 0, padh), mode='replicate')
                if prev_conf_full is not None
                else None
            )

            E = torch.zeros(b, c, height + padh, width + padw, dtype=torch.float32)
            E_conf = torch.zeros(b, 1, height + padh, width + padw, dtype=torch.float32)
            has_conf = False
            W = torch.zeros_like(E)
            curr_k_dict, curr_v_dict = {}, {}

            for h_idx in h_idx_list:
                for w_idx in w_idx_list:
                    key = f'{h_idx}-{w_idx}'
                    in_c = curr_pad[..., h_idx:h_idx + tile, w_idx:w_idx + tile]
                    in_p = prev_pad[..., h_idx:h_idx + tile, w_idx:w_idx + tile]
                    in_conf = (
                        conf_pad[..., h_idx:h_idx + tile, w_idx:w_idx + tile]
                        if conf_pad is not None
                        else None
                    )
                    x = torch.concat([in_p.unsqueeze(1), in_c.unsqueeze(1)], dim=1)
                    if prev_k_dict is not None:
                        old_k = [t.to(self.device) if t is not None else None for t in prev_k_dict[key]]
                        old_v = [t.to(self.device) if t is not None else None for t in prev_v_dict[key]]
                    else:
                        old_k, old_v = None, None
                    out_p, k_c, v_c, conf_p = self.net_g(
                        x, old_k, old_v, prev_conf=in_conf, return_conf=True
                    )
                    curr_k_dict[key] = [t.detach().cpu() if t is not None else None for t in k_c]
                    curr_v_dict[key] = [t.detach().cpu() if t is not None else None for t in v_c]
                    E[..., h_idx:h_idx + tile, w_idx:w_idx + tile].add_(out_p.detach().cpu())
                    W[..., h_idx:h_idx + tile, w_idx:w_idx + tile].add_(1.0)
                    if conf_p is not None:
                        has_conf = True
                        E_conf[..., h_idx:h_idx + tile, w_idx:w_idx + tile].add_(conf_p.detach().cpu())

            prev_k_dict, prev_v_dict = curr_k_dict, curr_v_dict
            restored = E.div_(W)[..., :height, :width]
            prev_restored = restored.clamp(0.0, 1.0)
            prev_conf_full = E_conf.div_(W[:, :1])[..., :height, :width] if has_conf else None
            self.outputs_list.append(restored)
            self.gt_lists.append(self.gt[:, j, :, :, :].detach().cpu())
            self.lq_lists.append(self.lq[:, j, :, :, :].detach().cpu())
    
    def non_cached_test(self):
        # proxy to the actual scores to save time.
        self.net_g.eval()
        with torch.no_grad():
            k_cache, v_cache = None, None
            pred, _, _, _ = self.net_g(self.lq.float(), k_cache, v_cache)
            if isinstance(pred, list):
                pred = pred[-1]
            self.output = pred
        self.net_g.train()

    def dist_validation(self, dataloader, current_iter, tb_logger, save_img, rgb2bgr, use_image):
        logger = get_root_logger()
        import os
        return self.nondist_validation(dataloader, current_iter, 
                                       tb_logger, save_img, 
                                       rgb2bgr, use_image)
    
    def nondist_validation(self, dataloader, current_iter, tb_logger,
                           save_img, rgb2bgr, use_image):
        with_metrics = self.opt['val'].get('metrics') is not None
        if with_metrics:
            self.metric_results = {
                metric: 0
                for metric in self.opt['val']['metrics'].keys()
            }
        rank, world_size = get_dist_info()
        if rank == 0:
            pbar = tqdm(total=len(dataloader), unit='image')
        cnt = 0
        
        for idx, val_data in enumerate(dataloader):
            if idx % world_size != rank:
                continue

            folder_name, img_name = val_data[len(val_data)-1][0][0].split('.', 1)
            self.feed_data(val_data)
            self.test()

            for temp_i  in range(len(self.outputs_list)):
                sr_img = self._tensor_to_vis_img(self.outputs_list[temp_i], rgb2bgr=rgb2bgr)
                gt_img = self._tensor_to_vis_img(self.gt_lists[temp_i], rgb2bgr=rgb2bgr)
                lq_img = self._tensor_to_vis_img(self.lq_lists[temp_i], rgb2bgr=rgb2bgr)

                if save_img:
                    # if self.opt['is_train']:
                    save_img_path = osp.join(self.opt['path']['visualization'],
                                            folder_name,
                                            f'{img_name}_frame{temp_i}_res.png')
                    
                    save_gt_img_path = osp.join(self.opt['path']['visualization'],
                                            folder_name,
                                            f'{img_name}_frame{temp_i}_gt.png')
                    
                    save_lq_img_path = osp.join(self.opt['path']['visualization'],
                    folder_name,
                    f'{img_name}_frame{temp_i}_lq.png')
                        
                    imwrite(sr_img, save_img_path)
                    imwrite(gt_img, save_gt_img_path)
                    imwrite(lq_img, save_lq_img_path)

                if with_metrics:
                    # calculate metrics
                    opt_metric = deepcopy(self.opt['val']['metrics'])
                    if use_image:
                        for name, opt_ in opt_metric.items():
                            metric_type = opt_.pop('type')
                            self.metric_results[name] += getattr(
                                metric_module, metric_type)(sr_img, gt_img, **opt_)
                    else:
                        for name, opt_ in opt_metric.items():
                            metric_type = opt_.pop('type')
                            self.metric_results[name] += getattr(
                                metric_module, metric_type)(self.outputs_list[temp_i], self.gt_lists[temp_i], **opt_)

                cnt += 1
                if rank == 0:
                    for _ in range(world_size):
                        pbar.update(1)
                        pbar.set_description(f'Test {img_name}')
        
        if rank == 0:
            pbar.close()
            
        current_metric = 0.
        if with_metrics:
            for metric in self.metric_results.keys():
                self.metric_results[metric] /= cnt
                current_metric = self.metric_results[metric]

            self._log_validation_metric_values(current_iter,
                                               tb_logger)
        return current_metric


    def _tensor_to_vis_img(self, tensor, rgb2bgr=True):
        """Convert 3ch RGB or 4ch packed Bayer tensor to uint8 image for metrics/visualization."""
        if tensor.dim() == 4 and tensor.shape[1] == 4:
            # Unpack 4ch Bayer (B, 4, H/2, W/2) -> 1ch (B, 1, H, W)
            unpacked = F.pixel_shuffle(tensor.detach().float().cpu().clamp(0, 1), 2)
            img = (unpacked[0, 0].numpy() * 255.0).round().astype(np.uint8)
            return img
        return tensor2img(tensor, rgb2bgr=rgb2bgr)

    def _log_validation_metric_values(self, current_iter, tb_logger):
        log_str = f'Validation,\t'
        for metric, value in self.metric_results.items():
            log_str += f'\t # {metric}: {value:.4f}'
        logger = get_root_logger()
        logger.info(log_str)
        if tb_logger:
            for metric, value in self.metric_results.items():
                tb_logger.add_scalar(f'metrics/{metric}', value, current_iter)

    def get_current_visuals(self):
        # pick the current frame.
        out_dict = OrderedDict()
        out_dict['lq'] = self.lq[:,1,:,:,:].detach().cpu()
        out_dict['result'] = self.output.detach().cpu()
        if hasattr(self, 'gt'):
            out_dict['gt'] = self.gt[:,1,:,:,:].detach().cpu()
        return out_dict

    def save(self, epoch, current_iter):
        self.save_network(self.net_g, 'net_g', current_iter)
        self.save_training_state(epoch, current_iter)