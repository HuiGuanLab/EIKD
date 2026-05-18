import os
from sympy import true
import yaml
from datetime import datetime

cfg = {}

cfg['model_name'] = 'RAL' #  RAL gmmformer_v2 ms_sl_net

cfg['dataset_name'] = 'activitynet'
cfg['seed'] = 9527
cfg['root'] = '/home/hl/code/EIKD'
cfg['data_root'] = '/home/hl/workspace/VisualSearch'

# retrieval model
cfg['student_train_name'] = 'llamb+origin'
cfg['student_gmm'] = False
cfg['student_model_name'] = cfg['model_name']

# implicit distillation
cfg['lmm_vid_feat_path'] = os.path.join(cfg['data_root'], 'lamra', cfg['dataset_name'],'vids')
cfg['lmm_text_feat_path'] = os.path.join(cfg['data_root'], 'lamra', cfg['dataset_name'],'activitynet_lamra_texts.hdf5')


# explicit distillation
cfg['use_teacher'] = True
cfg['teacher_train_name'] = 'llamb+origin'
cfg['teacher_gmm'] = True
cfg['teacher_model_name'] = cfg['model_name']
cfg['gmm_warmup_epoch'] = 0
cfg['init_distillation_weight'] = 0.0025 
cfg["dynamic_margin_threshold"] = 0.003



cfg['visual_feature'] = 'i3d' # i3d clip
cfg['q_feat_size'] = 1024 # 1024 512


cfg['teacher_margin'] = 0.1
cfg['margin'] = 0.2



cfg['collection'] = 'activitynet'
cfg['map_size'] = 32
cfg['clip_scale_w'] = 0.7
cfg['frame_scale_w'] = 0.3
# 获取当前时间并格式化为字符串，例如：2023-10-05_14-30-00
current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

# 在路径中加入时间信息
if cfg['use_teacher']:
    cfg['model_root'] = os.path.join(cfg['root'], 'results', cfg['dataset_name'], cfg['student_model_name'], "teacher_%s student_%s" % (cfg['teacher_train_name'], cfg['student_train_name']), current_time)
else:
    cfg['model_root'] = os.path.join(cfg['root'], 'results', cfg['dataset_name'], cfg['student_model_name'], cfg['student_train_name'], current_time)
cfg['ckpt_path'] = os.path.join(cfg['model_root'], 'ckpt')


# distillation
cfg['distill_loss_decay'] = 'exp'
cfg['exponential_k'] = 0.95
cfg['linear_k']=-0.01
cfg['sigmoid_k']=800
cfg['linear_b']=1

# extra
cfg['sft_factor'] = 0.6


# dataset
cfg['num_workers'] = 32
cfg['no_core_driver'] = False
cfg['no_pin_memory'] = True


# opt
cfg['lr'] = 0.00025 
cfg['teacher_lr'] = 0.0005 
cfg['lr_warmup_proportion'] = 0.01
cfg['wd'] = 0.01



# train
cfg['hard_negative_start_epoch'] = 20
cfg['hard_pool_size'] = 20
cfg['use_hard_negative'] = False
cfg['loss_factor'] = [0.02, 0.04, 0.003, 0.11]
cfg['neg_factor'] = [0.2, 32, 1]
cfg['teacher_batchsize'] = 128
cfg['batchsize'] = 128
cfg['n_epoch'] = 100
cfg['max_es_cnt'] = 10

# eval
cfg['eval_query_bsz'] = 50
cfg['eval_context_bsz'] = 100


# model
cfg['max_desc_l'] = 30
cfg['max_ctx_l'] = 128
cfg['sub_feat_size'] = 768
cfg['max_position_embeddings'] = 300
cfg['hidden_size'] = 384
cfg['n_heads'] = 4
cfg['input_drop'] = 0.31
cfg['drop'] = 0.31
cfg['initializer_range'] = 0.02


cfg['num_workers'] = 1 if cfg['no_core_driver'] else cfg['num_workers']
cfg['pin_memory'] = not cfg['no_pin_memory']


if not os.path.exists(cfg['model_root']):
    os.makedirs(cfg['model_root'], exist_ok=True)
if not os.path.exists(cfg['ckpt_path']):
    os.makedirs(cfg['ckpt_path'], exist_ok=True)


def get_cfg_defaults():
    with open(os.path.join(cfg['model_root'], 'hyperparams.yaml'), 'w') as yaml_file:
        yaml.dump(cfg, yaml_file)
    return cfg