import os
import ipdb
from torch.utils.data import DataLoader

from Utils.basic_utils import BigFile, read_dict
from Datasets.data_provider import Dataset4PRVR, VisDataSet4PRVR, TxtDataSet4PRVR, \
                    collate_train, collate_frame_val, collate_text_val, read_video_ids

def get_cap_file(train_name, trainCollection, valCollection):
    
    if train_name == 'origin':
        cap_file = {'train': '%s.caption.txt' % trainCollection, # origin 
                    'val': '%s.caption.txt' % valCollection,
                    }
    elif train_name == 'llamb+origin':
        cap_file = {'train': '%s.llamb+origin.caption.txt' % trainCollection, # .pseudo
                    'val': '%s.caption.txt' % valCollection,
                    }
    return cap_file


def get_text_feat_path(visual_feature, train_name, rootpath, collection):
    
    # 训练文本特征路径
    if visual_feature == 'clip':
        if train_name == 'origin':
            text_pseudo_feat_path = os.path.join(rootpath, collection, 'TextData', 'clip_ViT_B_32_%s_query_word_feat.hdf5' % collection)
        elif train_name == 'llamb+origin':
            text_pseudo_feat_path = os.path.join(rootpath, collection, 'TextData', 'clip_ViT_B_32_%s_llamb+origin_query_feat.hdf5' % collection)
    else:
        # 伪标签文本特征路径
        if train_name == 'origin':
            text_pseudo_feat_path = os.path.join(rootpath, collection, 'TextData', 'roberta_%s_query_feat.hdf5' % collection)
        elif train_name == 'llamb+origin':
            text_pseudo_feat_path = os.path.join(rootpath, collection, 'TextData', 'roberta_%s_llamb+origin_query_feat.hdf5' % collection)
       
    return text_pseudo_feat_path
def get_datasets(cfg):

    rootpath = cfg['data_root']
    collection = cfg['collection']

    trainCollection = '%strain' % collection
    valCollection = '%sval' % collection

    lmm_vid_feat_path = cfg['lmm_vid_feat_path']
    lmm_text_feat_path = cfg['lmm_text_feat_path']


    # 原始文本特征路径，包含测试文本，一定要加载的
    if cfg["visual_feature"] == 'clip':
        text_feat_path = os.path.join(rootpath, collection, 'TextData', 'clip_ViT_B_32_%s_query_word_feat.hdf5' % collection)
    else:
        text_feat_path = os.path.join(rootpath, collection, 'TextData', 'roberta_%s_query_feat.hdf5' % collection)

    cfg['origin_text_path'] = os.path.join(rootpath, collection, 'TextData', '%s.caption.txt' % trainCollection)
    cfg["origin_text_feat_path"] = text_feat_path

    # 加载student训练文本

    print("student_train_name: ", cfg["student_train_name"])
    student_cap_file = get_cap_file(cfg["student_train_name"], trainCollection, valCollection)   
    print("student_cap_file: ", student_cap_file['train'])

    student_text_pseudo_feat_path = get_text_feat_path(cfg["visual_feature"], cfg["student_train_name"], rootpath, collection)
    print("student_text_pseudo_feat_path: ", student_text_pseudo_feat_path)
    print("student_gmm: ", cfg["student_gmm"])
    # caption
    student_caption_files = {x: os.path.join(rootpath, collection, 'TextData', student_cap_file[x]) for x in student_cap_file}

    # 加载teacher训练文本
    if cfg["use_teacher"]: 
        print("teacher_train_name: ", cfg["teacher_train_name"])
        teacher_cap_file = get_cap_file(cfg["teacher_train_name"], trainCollection, valCollection)   
        print("teacher_cap_file: ", teacher_cap_file['train'])
        
        teacher_text_pseudo_feat_path = get_text_feat_path(cfg["visual_feature"], cfg["teacher_train_name"], rootpath, collection)
        print("teacher_text_pseudo_feat_path: ", teacher_text_pseudo_feat_path)   
        print("teacher_gmm: ", cfg["teacher_gmm"])
        
        teacher_caption_files = {x: os.path.join(rootpath, collection, 'TextData', teacher_cap_file[x]) for x in teacher_cap_file}
    

    
    

    # Load visual features
    if cfg["visual_feature"] == 'clip':
        visual_feats = os.path.join(rootpath, collection, 'FeatureData', 'new_clip_vit_32_%s_vid_features.hdf5'% collection)
        video2frames = None
    else:
        if collection == 'qvhighlight':
            visual_feats = os.path.join(rootpath, collection, 'FeatureData', 'i3d_1024_%s_vid_features.hdf5' % collection)
            video2frames = None
        else:
            visual_feat_path = os.path.join(rootpath, collection, 'FeatureData', cfg['visual_feature'])
            visual_feats = BigFile(visual_feat_path)
            video2frames = read_dict(os.path.join(rootpath, collection, 'FeatureData', cfg['visual_feature'], 'video2frames.txt'))
    if cfg["visual_feature"] == 'clip':
        cfg['visual_feat_dim'] = 512
    else:
        if collection == 'qvhighlight':
            cfg['visual_feat_dim'] = 1024
        else:
            cfg['visual_feat_dim'] = visual_feats.ndims

    
    student_train_dataset = Dataset4PRVR(student_caption_files['train'], visual_feats, student_text_pseudo_feat_path, cfg, lmm_vid_feat_path,lmm_text_feat_path,video2frames=video2frames)
    if cfg["use_teacher"]: 
        teacher_train_dataset = Dataset4PRVR(teacher_caption_files['train'], visual_feats, teacher_text_pseudo_feat_path, cfg, lmm_vid_feat_path,lmm_text_feat_path,video2frames=video2frames)

    val_text_dataset = TxtDataSet4PRVR(student_caption_files['val'], text_feat_path, cfg)

    val_video_ids_list = read_video_ids(student_caption_files['val'])
    val_video_dataset = VisDataSet4PRVR(visual_feats, video2frames, cfg, video_ids=val_video_ids_list)


    ###### 测试

    testCollection = '%stest' % collection
    test_cap_file = {'test': '%s.caption.txt' % testCollection}

    # caption
    test_caption_files = {x: os.path.join(rootpath, collection, 'TextData', test_cap_file[x])
                     for x in test_cap_file}
    
    if cfg["visual_feature"] == 'clip':
        test_text_feat_path = os.path.join(rootpath, collection, 'TextData', 'clip_ViT_B_32_%s_query_word_feat.hdf5' % collection)
    else:
        test_text_feat_path = os.path.join(rootpath, collection, 'TextData', 'roberta_%s_query_feat.hdf5' % collection)
    
    # Load visual features
    if cfg["visual_feature"] == 'clip':
        test_visual_feats = os.path.join(rootpath, collection, 'FeatureData', 'new_clip_vit_32_%s_vid_features.hdf5'% collection)
        test_video2frames = None
    else:
        if collection == 'qvhighlight':
            test_visual_feats = os.path.join(rootpath, collection, 'FeatureData', 'i3d_1024_%s_vid_features.hdf5' % collection)
            test_video2frames = None
        else:
            test_visual_feat_path = os.path.join(rootpath, collection, 'FeatureData', cfg['visual_feature'])
            test_visual_feats = BigFile(test_visual_feat_path)
            test_video2frames =  read_dict(os.path.join(rootpath, collection, 'FeatureData', cfg['visual_feature'], 'video2frames.txt'))


    test_video_ids_list = read_video_ids(test_caption_files['test'])
    test_vid_dataset = VisDataSet4PRVR(test_visual_feats, test_video2frames, cfg, video_ids=test_video_ids_list)
    test_text_dataset = TxtDataSet4PRVR(test_caption_files['test'], test_text_feat_path, cfg)

    student_loader = None
    teacher_loader = None

    student_loader = DataLoader(dataset=student_train_dataset,
                            batch_size=cfg['batchsize'],
                            shuffle=True,
                            pin_memory=cfg['pin_memory'],
                            num_workers=cfg['num_workers'],
                            collate_fn=collate_train)
    if cfg["use_teacher"]: 
        teacher_loader = DataLoader(dataset=teacher_train_dataset,
                              batch_size=cfg['teacher_batchsize'],
                              shuffle=True,
                              pin_memory=cfg['pin_memory'],
                              num_workers=cfg['num_workers'],
                              collate_fn=collate_train)
    
    context_dataloader = DataLoader(val_video_dataset,
                                    collate_fn=collate_frame_val,
                                    batch_size=cfg['eval_context_bsz'],
                                    num_workers=cfg['num_workers'],
                                    shuffle=False,
                                    pin_memory=cfg['pin_memory'])
    query_eval_loader = DataLoader(val_text_dataset,
                                   collate_fn=collate_text_val,
                                   batch_size=cfg['eval_query_bsz'],
                                   num_workers=cfg['num_workers'],
                                   shuffle=False,
                                   pin_memory=cfg['pin_memory'])
    test_context_dataloader = DataLoader(test_vid_dataset,
                                    collate_fn=collate_frame_val,
                                    batch_size=cfg['eval_context_bsz'],
                                    num_workers=cfg['num_workers'],
                                    shuffle=False,
                                    pin_memory=cfg['pin_memory'])
    test_query_eval_loader = DataLoader(test_text_dataset,
                                   collate_fn=collate_text_val,
                                   batch_size=cfg['eval_query_bsz'],
                                   num_workers=cfg['num_workers'],
                                   shuffle=False,
                                   pin_memory=cfg['pin_memory'])

    return cfg,  context_dataloader, query_eval_loader, test_context_dataloader, test_query_eval_loader, student_loader, teacher_loader