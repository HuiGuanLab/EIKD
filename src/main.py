import os
import argparse
import numpy as np
import random
import sys
import time
from tqdm import tqdm
import ipdb
import pickle
from collections import OrderedDict
import torch
import torch.nn as nn
import math
from Configs.builder import get_configs
from Models.builder import get_models
from Datasets.builder import get_datasets
from Opts.builder import get_opts
from Losses.builder import get_losses
from Validations.builder import get_validations
from sklearn.mixture import GaussianMixture
from Utils.basic_utils import AverageMeter, BigFile, read_dict, log_config
from Utils.utils import set_seed, set_log, gpu, save_ckpt, load_ckpt
from torch.utils.tensorboard import SummaryWriter

root_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, root_path)



parser = argparse.ArgumentParser(description="Partially Relevant Video Retrieval")
parser.add_argument(
    '-d', '--dataset_name', default='qvhighlight', type=str, metavar='DATASET', help='dataset name', 
    choices=['tvr', 'act', 'cha', 'qvhighlight']
)
parser.add_argument(
    '--gpu', default = '0,1', type = str, help = 'specify gpu device'
    )
parser.add_argument('--eval', action='store_true')
parser.add_argument('--resume', default='', type=str)

args = parser.parse_args()

def fit_gmm(epoch, train_loader, model, criterion, cfg):


    model.eval()
    if epoch >= cfg['hard_negative_start_epoch']:
        criterion.cfg['use_hard_negative'] = True
    else:
        criterion.cfg['use_hard_negative'] = False

    

    # timer_fit_gmm = time.time()
    clip_nce_losses = []
    clip_trip_losses = []
    frame_nce_losses = []
    frame_trip_losses = []
    
    train_bar = tqdm(train_loader, desc="epoch " + str(epoch) + " fit_gmm Iteration", total=len(train_loader),
                    unit="batch", dynamic_ncols=True)

    for idx, batch in enumerate(train_bar):   
       
        batch = gpu(batch, model.device)

        input_list = model(batch)

        clip_nce_loss, clip_trip_loss, frame_nce_loss, frame_trip_loss\
            = criterion.fit_gmm(input_list, batch)
        
        clip_nce_losses.extend(clip_nce_loss)
        clip_trip_losses.extend(clip_trip_loss)
        frame_nce_losses.extend(frame_nce_loss)
        frame_trip_losses.extend(frame_trip_loss)
        
    clip_nce_losses = np.array(clip_nce_losses)
    clip_trip_losses = np.array(clip_trip_losses)
    frame_nce_losses = np.array(frame_nce_losses)
    frame_trip_losses = np.array(frame_trip_losses)
    
    clip_nce_losses = (clip_nce_losses - clip_nce_losses.min()) / (clip_nce_losses.max() - clip_nce_losses.min())
    clip_trip_losses = (clip_trip_losses - clip_trip_losses.min()) / (clip_trip_losses.max() - clip_trip_losses.min())
    frame_nce_losses = (frame_nce_losses - frame_nce_losses.min()) / (frame_nce_losses.max() - frame_nce_losses.min())
    frame_trip_losses = (frame_trip_losses - frame_trip_losses.min()) / (frame_trip_losses.max() - frame_trip_losses.min())
    
    clip_nce_gmm = GaussianMixture(n_components=2, max_iter=100, tol=1e-2, reg_covar=5e-4)
    clip_nce_gmm.fit(clip_nce_losses.reshape(-1, 1))
    criterion.clip_nce_gmm = clip_nce_gmm
    
    clip_trip_gmm = GaussianMixture(n_components=2, max_iter=100, tol=1e-2, reg_covar=5e-4)
    clip_trip_gmm.fit(clip_trip_losses.reshape(-1, 1))
    criterion.clip_trip_gmm = clip_trip_gmm
    
    frame_nce_gmm = GaussianMixture(n_components=2, max_iter=100, tol=1e-2, reg_covar=5e-4)
    frame_nce_gmm.fit(frame_nce_losses.reshape(-1, 1))
    criterion.frame_nce_gmm = frame_nce_gmm
    
    frame_trip_gmm = GaussianMixture(n_components=2, max_iter=100, tol=1e-2, reg_covar=5e-4)
    frame_trip_gmm.fit(frame_trip_losses.reshape(-1, 1))
    criterion.frame_trip_gmm = frame_trip_gmm
    
   

def train_one_epoch(epoch, model, criterions, cfg, optimizer, student_loader, teacher_loader, writer=None):
    student_model, teacher_model = model[0], model[1]
    student_optimizer, teacher_optimizer = optimizer[0], optimizer[1]
    student_criterion, teacher_criterion = criterions[0], criterions[1]
    
    if epoch >= cfg['hard_negative_start_epoch']:
        student_criterion.cfg['use_hard_negative'] = True
        teacher_criterion.cfg['use_hard_negative'] = True
    else:
        student_criterion.cfg['use_hard_negative'] = False
        teacher_criterion.cfg['use_hard_negative'] = False

    teacher_loss_meters = None
    if cfg["use_teacher"]:
        teacher_model.train()
        teacher_train_bar = tqdm(teacher_loader, desc=f"teacher_train epoch {epoch}", total=len(teacher_loader),
                                     unit="batch", dynamic_ncols=True)
        teacher_loss_meters = OrderedDict(clip_nce_loss=AverageMeter(), clip_trip_loss=AverageMeter(),
                                          frame_nce_loss=AverageMeter(), frame_trip_loss=AverageMeter(),
                                          qdl_loss=AverageMeter(), ot_loss=AverageMeter(),
                                          kl_loss=AverageMeter(), kl_lmm=AverageMeter(),
                                        MIL_loss=AverageMeter(), vib_loss=AverageMeter(),
                                          loss_overall=AverageMeter())

        for idx, batch in enumerate(teacher_train_bar):
            batch = gpu(batch, teacher_model.device)
            teacher_optimizer.zero_grad()

            input_list = teacher_model(batch)
            input_list.append(None)
            if cfg['teacher_gmm'] and epoch < cfg['gmm_warmup_epoch']:
                loss, loss_dict = teacher_criterion(input_list, batch, student=True)
            else:
                loss, loss_dict = teacher_criterion(input_list, batch, student=False)
            loss.backward()
            teacher_optimizer.step()

            for k, v in loss_dict.items():
                teacher_loss_meters[k].update(float(v))

            teacher_train_bar.set_description(f'exp: {cfg["teacher_model_name"]} epoch:{epoch:2d} iter:{idx:3d} loss:{loss:.4f}')

        # ✏️ 写入 TensorBoard
        if writer is not None:
            for k, meter in teacher_loss_meters.items():
                writer.add_scalar(f"Teacher/{k}", meter.avg, epoch)

    student_loss_meters = OrderedDict(clip_nce_loss=AverageMeter(), clip_trip_loss=AverageMeter(),
                                      frame_nce_loss=AverageMeter(), frame_trip_loss=AverageMeter(),
                                      qdl_loss=AverageMeter(), ot_loss=AverageMeter(),
                                      kl_loss=AverageMeter(), kl_lmm=AverageMeter(),
                                       MIL_loss=AverageMeter(), vib_loss=AverageMeter(), loss_overall=AverageMeter())

    student_model.train()
    student_train_bar = tqdm(student_loader, desc=f"student_train epoch {epoch}", total=len(student_loader),
                             unit="batch", dynamic_ncols=True)

    if cfg['distill_loss_decay'] is not None and cfg['teacher_gmm'] and epoch >= cfg['gmm_warmup_epoch']:
        assert cfg['distill_loss_decay'] in ['exp', 'sigmoid', 'linear', 'None']
        if cfg['distill_loss_decay'] == 'exp':
            student_criterion.distillation_weight = cfg['exponential_k'] ** (epoch - cfg['gmm_warmup_epoch'])
            student_criterion.clip_distillation_weight = cfg['exponential_k'] ** (epoch)
        elif cfg['distill_loss_decay'] == 'linear':
            student_criterion.distillation_weight = max(cfg['linear_k'] * (epoch - cfg['gmm_warmup_epoch']) + cfg['linear_b'], 0.05)
        elif cfg['distill_loss_decay'] == 'sigmoid':
            student_criterion.distillation_weight = cfg['sigmoid_k'] / (
                    cfg['sigmoid_k'] + math.exp((epoch - cfg['gmm_warmup_epoch']) * (epoch - cfg['n_epoch']) / cfg['sigmoid_k']))
        elif cfg['distill_loss_decay'] == 'None':
            student_criterion.distillation_weight = 1

    for idx, batch in enumerate(student_train_bar):
        batch = gpu(batch, student_model.device)
        student_optimizer.zero_grad()

        input_list = student_model(batch)
        if cfg["use_teacher"] and epoch >= cfg['gmm_warmup_epoch']:
            teacher_model.eval()
            input_list.append(gpu(teacher_model(gpu(batch, teacher_model.device)), student_model.device))
        else:
            input_list.append(None)

        loss, loss_dict = student_criterion(input_list, batch, student=True)
        loss.backward()
        student_optimizer.step()

        for k, v in loss_dict.items():
            student_loss_meters[k].update(float(v))

        student_train_bar.set_description(f'exp: {cfg["student_model_name"]} epoch:{epoch:2d} iter:{idx:3d} loss:{loss:.4f}')

    # ✏️ 写入 TensorBoard
    if writer is not None:
        for k, meter in student_loss_meters.items():
            writer.add_scalar(f"Student/{k}", meter.avg, epoch)

    return student_loss_meters, teacher_loss_meters

def val_one_epoch(epoch, context_dataloader, query_eval_loader, model, val_criterion, cfg, optimizer, best_val, loss_meters, logger, model_type='student'):
    
    logger.info(f'{model_type} Validation')
    val_meter = val_criterion(model, context_dataloader, query_eval_loader)

    if val_meter[4] > best_val[4]:
        es = False
        sc = 'New Best Model !!!'
        best_val = val_meter
        save_ckpt(model, optimizer, cfg, os.path.join(cfg['model_root'], f'{model_type}_best.ckpt'), epoch, best_val)
    else:
        es = True
        sc = 'A Relative Failure Epoch'
                
    logger.info('==========================================================================================================')
    logger.info(f'{model_type} Validation results')
    logger.info('Epoch: {:2d}    {}'.format(epoch, sc))
    # logger.info('Average Loss: {:.4f}'.format(loss_meter))
    for k,v in loss_meters.items():
        logger.info('{}: {:.4f}'.format(k, v.avg))
    logger.info('R@1: {:.1f}'.format(val_meter[0]))
    logger.info('R@5: {:.1f}'.format(val_meter[1]))
    logger.info('R@10: {:.1f}'.format(val_meter[2]))
    logger.info('R@100: {:.1f}'.format(val_meter[3]))
    logger.info('Rsum: {:.1f}'.format(val_meter[4]))
    logger.info('Best: R@1: {:.1f} R@5: {:.1f} R@10: {:.1f} R@100: {:.1f} Rsum: {:.1f}'.format(best_val[0], best_val[1], best_val[2], best_val[3], best_val[4]))
    logger.info('==========================================================================================================')
        
    return val_meter, best_val, es


def validation(context_dataloader, query_eval_loader, model, val_criterion, cfg, logger, resume):

    val_meter = val_criterion(model, context_dataloader, query_eval_loader)
    
    logger.info('==========================================================================================================')
    logger.info('Testing from: {}'.format(resume))
    logger.info('R@1: {:.1f}'.format(val_meter[0]))
    logger.info('R@5: {:.1f}'.format(val_meter[1]))
    logger.info('R@10: {:.1f}'.format(val_meter[2]))
    logger.info('R@100: {:.1f}'.format(val_meter[3]))
    logger.info('Rsum: {:.1f}'.format(val_meter[4]))
    logger.info('==========================================================================================================')


def main():
    cfg = get_configs(args.dataset_name)

    # set logging
    logger = set_log(cfg['model_root'], 'log.txt')
    logger.info('Partially Relevant Video Retrieval Training: {}'.format(cfg['dataset_name']))

    writer = SummaryWriter(log_dir=os.path.join(cfg['model_root'], 'tensorboard'))

    # set seed
    set_seed(cfg['seed'])
    logger.info('set seed: {}'.format(cfg['seed']))

    # hyper parameter
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device_ids = range(torch.cuda.device_count())
    logger.info('used gpu: {}'.format(args.gpu))

    logger.info('Hyper Parameter ......')
    logger.info(cfg)

    # dataset
    logger.info('Loading Data ......')
    cfg, context_dataloader, query_eval_loader, test_context_dataloader, test_query_eval_loader, student_loader, teacher_loader = get_datasets(cfg)

    # model
    logger.info('Loading Model ......') 
   
    
    student_model = get_models(cfg, 'student')

    if cfg["use_teacher"]: 
        teacher_model = get_models(cfg, 'teacher')
    # initial
    current_epoch = -1
    es_cnt = 0
    student_best_val = [0., 0., 0., 0., 0.]
    teacher_best_val = [0., 0., 0., 0., 0.]
    if args.resume != '':
        logger.info('Resume from {}'.format(args.resume))
        _, model_state_dict, optimizer_state_dict, _, student_best_val = load_ckpt(args.resume)
        student_model.load_state_dict(model_state_dict)
    
    
    
    if cfg["use_teacher"]: 
        cfg['teacher_device'] = torch.device("cuda:1")
        teacher_model = teacher_model.to(cfg['teacher_device'])
        teacher_model.device = cfg['teacher_device']

    cfg['student_device'] = torch.device("cuda:0")
    student_model = student_model.to(cfg['student_device'])
    student_model.device = cfg['student_device']
    
    # if len(device_ids) > 1:
    #     model = nn.DataParallel(model)
    
    criterions = []
    criterions.append(get_losses(cfg)) # student
    criterions.append(get_losses(cfg)) # teacher
    val_criterion = get_validations(cfg)

    if args.eval:
        if args.resume == '':
            logger.info('No trained ckpt load !!!') 
        else:
            with torch.no_grad():
                validation(test_context_dataloader, test_query_eval_loader, student_model, val_criterion, cfg, logger, args.resume)
        exit(0)
    optimizers = []

    if student_loader != None:
        optimizers.append(get_opts(cfg, student_model, student_loader))
    if teacher_loader != None:
        optimizers.append(get_opts(cfg, teacher_model, teacher_loader, False))
    else:
        optimizers.append(None)

    if args.resume != '':
        optimizers[0].load_state_dict(optimizer_state_dict)
    
    logger.info(f"distill_loss_decay: {cfg['distill_loss_decay']}") 

    for epoch in range(current_epoch + 1, cfg['n_epoch']):
        if epoch >= cfg["gmm_warmup_epoch"]:
            if cfg['student_gmm'] == True:
                fit_gmm(epoch, student_loader, student_model, criterions[0], cfg)
      
            if cfg['use_teacher'] == True and cfg['teacher_gmm'] == True:
                fit_gmm(epoch, student_loader, teacher_model, criterions[1], cfg)

        models = [student_model, teacher_model] if cfg["use_teacher"] else [student_model, None]
        ############## train
        student_loss_meters, teacher_loss_meters = train_one_epoch(
            epoch, models, criterions, cfg, optimizers, student_loader, teacher_loader, writer
        )

        ############## val
        with torch.no_grad():
            if cfg['use_teacher']:
                teacher_val_meter, teacher_best_val, es = val_one_epoch(epoch, context_dataloader, query_eval_loader, teacher_model, 
                        val_criterion, cfg, optimizers[1], teacher_best_val, teacher_loss_meters, logger, 'teacher')
            
            student_val_meter, student_best_val, es = val_one_epoch(epoch, context_dataloader, query_eval_loader, student_model, 
                    val_criterion, cfg, optimizers[0], student_best_val, student_loss_meters, logger, 'student')

        ############## early stop
        if not es:
            es_cnt = 0
        else:
            es_cnt += 1
            if cfg['max_es_cnt'] != -1 and es_cnt > cfg['max_es_cnt']:  # early stop
                logger.info('Early Stop !!!') 
                writer.close()
                exit(0)
    writer.close()


if __name__ == '__main__':
    main()