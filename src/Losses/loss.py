import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from easydict import EasyDict as edict
from Models.gmmformerV2.model_components import clip_nce, frame_nce
from scipy.optimize import linear_sum_assignment
import ipdb

class query_diverse_loss(nn.Module):
    def __init__(self, config):
        torch.nn.Module.__init__(self)
        self.mrg = config['neg_factor'][0]
        self.alpha = config['neg_factor'][1]
        self.lamda = config['neg_factor'][2]
        
    def forward(self, x, label_dict):

        bs = x.shape[0]
        x = F.normalize(x, dim=-1)
        cos = torch.matmul(x, x.t())

        N_one_hot = torch.zeros((bs, bs))
        for i, label in label_dict.items():
            N_one_hot[label[0]:(label[-1]+1), label[0]:(label[-1]+1)] = torch.ones((len(label), len(label)))
        N_one_hot = N_one_hot - torch.eye(bs)
        N_one_hot = N_one_hot.to(x.device)
    
        neg_exp = torch.exp(self.alpha * (cos + self.mrg))
        
        N_sim_sum = torch.where(N_one_hot == 1, neg_exp, torch.zeros_like(neg_exp))
        focal = torch.where(N_one_hot == 1, cos, torch.zeros_like(cos))
    
        neg_term = (((1 + focal) ** self.lamda) * torch.log(1 + N_sim_sum)).sum(dim=0).sum() / bs
        
        return neg_term


class loss(nn.Module):
    def __init__(self, cfg):
        super(loss, self).__init__()
        self.cfg = cfg
        self.clip_nce_criterion = clip_nce(reduction='mean')
        self.video_nce_criterion = clip_nce(reduction='mean')

        self.qdl = query_diverse_loss(cfg)
        
        
        self.clip_nce_criterion_gmm = clip_nce(reduction='gmm')
        self.video_nce_criterion_gmm = clip_nce(reduction='gmm')

        self.clip_nce_gmm = None
        self.frame_nce_gmm = None
        
        self.frame_trip_gmm = None
        self.clip_trip_gmm = None
        
        self.frame_trip_gmm_ = None
        self.clip_trip_gmm_ = None

        self.threshold = 0.0 # 区分噪声和干净样本的门限值
        self.distillation_weight = 1
        self.clip_distillation_weight = 1

        self.trip_margin = 0.1

    def forward(self, input_list, batch, student=True):
        '''
        param: query_labels: List[int]
        param: clip_scale_scores.shape = [5*bs,bs]
        param: frame_scale_scores.shape = [5*bs,5*bs]
        param: clip_scale_scores_.shape = [5*bs,bs]
        param: frame_scale_scores_.shape = [5*bs,5*bs]
        param: label_dict: Dict[List]
        '''
        if student:
            self.trip_margin = self.cfg['margin'] 
        else:
            self.trip_margin = self.cfg['teacher_margin'] 
        query_labels = batch['text_labels']
        frame_video_mask = batch['videos_mask']
        pseudo_cap_mask = batch['pseudo_cap_mask']
        
        clip_scale_scores = input_list[0]
        clip_scale_scores_ = input_list[1]
        label_dict = input_list[2]
        frame_scale_scores = input_list[3]
        frame_scale_scores_ = input_list[4]

        clip_scale_scores_finegrained = input_list[5]
        frame_scale_scores_finegrained = input_list[6]

        query = input_list[7]
        
        vid_proposal_feat = input_list[8]

        MIL_loss, vib_loss = 0.0, 0.0

        if self.cfg['model_name'] == 'RAL':
             MIL_loss, vib_loss = input_list[10],input_list[11]
        

        # explicit knowledge distillation
        kl_loss = 0.0
        if self.cfg['use_teacher'] and input_list[-1] is not None:
            teacher_input_list = input_list[-1]

            teacher_clip_scale_scores = teacher_input_list[0]
            teacher_clip_scale_scores_ = teacher_input_list[1]
            teacher_label_dict = teacher_input_list[2]
            teacher_frame_scale_scores = teacher_input_list[3]
            teacher_frame_scale_scores_ = teacher_input_list[4]
            teacher_clip_scale_scores_finegrained = teacher_input_list[5]
            teacher_frame_scale_scores_finegrained = teacher_input_list[6]
            clip_video_mask = torch.ones(
                clip_scale_scores_finegrained.shape[-1], clip_scale_scores_finegrained.shape[1],
                device=clip_scale_scores_finegrained.device,
                dtype=clip_scale_scores_finegrained.dtype,
                requires_grad=False
            )

            clip_scale_kl_loss = self.compute_kl_loss(clip_scale_scores_finegrained, teacher_clip_scale_scores_finegrained, clip_video_mask,
                                       0.2,mode='frame_score',query_labels=batch['text_labels'])

            frame_scale_kl_loss = self.compute_kl_loss(frame_scale_scores_finegrained, teacher_frame_scale_scores_finegrained, frame_video_mask,
                                       0.2,mode='frame_score',query_labels=batch['text_labels'])

            
            kl_loss = self.cfg['init_distillation_weight'] * self.distillation_weight * (frame_scale_kl_loss + clip_scale_kl_loss)
                                     

        
        if student: 
            clean_data = input_list[9]
            clip_scale_scores   = clean_data[0]  
            clip_scale_scores_  = clean_data[1]
            frame_scale_scores  = clean_data[2]
            frame_scale_scores_ = clean_data[3]
            query_labels = clean_data[5]
            label_dict = clean_data[4]
            query = clean_data[6]
            clean_frame_scale_scores_finegrained = clean_data[7]
            if self.cfg['model_name'] == 'RAL':
                MIL_loss, vib_loss  = clean_data[8],clean_data[9]
       
        if self.clip_nce_gmm == None:
            clip_nce_loss = self.cfg['loss_factor'][0] * self.clip_nce_criterion(query_labels, label_dict, clip_scale_scores_)
        else:
            clip_nce_loss_t2v, clip_nce_loss_v2t = self.clip_nce_criterion_gmm(
                query_labels, label_dict, clip_scale_scores_
            )


            mask_t2v = torch.isfinite(clip_nce_loss_t2v)
            mask_v2t = torch.isfinite(clip_nce_loss_v2t)

            clean_loss_t2v = clip_nce_loss_t2v[mask_t2v]
            clean_loss_v2t = clip_nce_loss_v2t[mask_v2t]

            if clean_loss_t2v.numel() == 0 or clean_loss_v2t.numel() == 0:
                print("⚠️ Warning: clip_nce_loss_t2v 或 clip_nce_loss_v2t 全为 NaN/Inf，跳过此 batch")
                clip_nce_loss = torch.tensor(0.0, device=clip_nce_loss_t2v.device, requires_grad=True)
            else:

                clean_loss_t2v_np = clean_loss_t2v.detach().cpu().numpy()
                clean_loss_v2t_np = clean_loss_v2t.detach().cpu().numpy()

             
                clean_loss_t2v_np = clean_loss_t2v_np[np.isfinite(clean_loss_t2v_np)]
                clean_loss_v2t_np = clean_loss_v2t_np[np.isfinite(clean_loss_v2t_np)]

                if clean_loss_t2v_np.size == 0 or clean_loss_v2t_np.size == 0:
                    clip_nce_loss = torch.tensor(0.0, device=clip_nce_loss_t2v.device, requires_grad=True)
                else:

                    noise_prob1 = noise_probability(self.clip_nce_gmm, clean_loss_t2v_np)
                    noise_prob2 = noise_probability(self.clip_nce_gmm, clean_loss_v2t_np)

                    w1 = np.where(noise_prob1 < self.threshold, 1, 1 - noise_prob1)
                    w2 = np.where(noise_prob2 < self.threshold, 1, 1 - noise_prob2)

                    w1 = torch.from_numpy(w1).to(clean_loss_t2v.device).type(clean_loss_t2v.dtype)
                    w2 = torch.from_numpy(w2).to(clean_loss_v2t.device).type(clean_loss_v2t.dtype)


                    result1 = clean_loss_t2v[:len(w1)] * w1
                    result2 = clean_loss_v2t[:len(w2)] * w2
                    clip_nce_loss = self.cfg['loss_factor'][0] * (result1.mean() + result2.mean())



            
       
        clip_trip_loss = self.get_clip_triplet_loss(clip_scale_scores, query_labels)
            
        if self.frame_nce_gmm == None:
            frame_nce_loss = self.cfg['loss_factor'][1] * self.video_nce_criterion(query_labels, label_dict, frame_scale_scores_)
        else:
            
            frame_nce_loss_t2v, frame_nce_loss_v2t = self.video_nce_criterion_gmm(
                query_labels, label_dict, frame_scale_scores_
            )

           
            mask_t2v = torch.isfinite(frame_nce_loss_t2v)  
            mask_v2t = torch.isfinite(frame_nce_loss_v2t)

            clean_loss_t2v = frame_nce_loss_t2v[mask_t2v]
            clean_loss_v2t = frame_nce_loss_v2t[mask_v2t]

            if clean_loss_t2v.numel() == 0 or clean_loss_v2t.numel() == 0:
                
                frame_nce_loss = torch.tensor(0.0, device=frame_nce_loss_t2v.device, requires_grad=True)
            else:
             
                noise_prob1 = noise_probability(
                    self.frame_nce_gmm, clean_loss_t2v.detach().cpu().numpy()
                )
                noise_prob2 = noise_probability(
                    self.frame_nce_gmm, clean_loss_v2t.detach().cpu().numpy()
                )

                w1 = np.where(noise_prob1 < self.threshold, 1, 1 - noise_prob1)
                w2 = np.where(noise_prob2 < self.threshold, 1, 1 - noise_prob2)

                
                w1 = torch.from_numpy(w1).to(clean_loss_t2v.device).type(clean_loss_t2v.dtype)
                w2 = torch.from_numpy(w2).to(clean_loss_v2t.device).type(clean_loss_v2t.dtype)

                weighted_loss1 = clean_loss_t2v * w1
                weighted_loss2 = clean_loss_v2t * w2

                frame_nce_loss = self.cfg['loss_factor'][1] * (
                    weighted_loss1.mean() + weighted_loss2.mean()
                )


        
        if self.cfg['student_model_name'] == 'ms_sl_net':
            frame_trip_loss = self.get_frame_trip_loss(frame_scale_scores)
        else:
            frame_trip_loss = self.get_clip_triplet_loss(frame_scale_scores, query_labels, is_frame=True)

        qdl_loss = 0.0
        if self.cfg['model_name'] != 'ms_sl_net':
            qdl_loss = self.cfg['loss_factor'][2] * self.qdl(query, label_dict)

        ot_loss = 0.0
        if self.cfg['model_name'] != 'ms_sl_net':
            total_sim = []
            for k, v in label_dict.items():
                temp_clip_emb = vid_proposal_feat[k]
                temp_text_emb = query[v]

                if temp_text_emb.shape[0] == 1:
                    continue

                sim = -1. * torch.matmul(F.normalize(temp_clip_emb, dim=-1), F.normalize(temp_text_emb, dim=-1).t()).permute(1, 0)
                indices = linear_sum_assignment(sim.detach().cpu())
                q_idx, c_idx = indices
                for i in range(q_idx.shape[0]):
                    total_sim.append(sim[q_idx[i], c_idx[i]])
            if len(total_sim) > 0:
                total_sim = 1 + torch.stack(total_sim).mean()
            else:
                total_sim = 0.0
            ot_loss = self.cfg['loss_factor'][3] *  total_sim

        kl_lmm = 0.0
        # implicit knowledge distillation
        if student:
            max_teacher_frame_scores, teacher_frame_scores \
                = self.get_sim_scores(batch['teacher_text'].squeeze(), batch['teacher_videos'],frame_video_mask)
            # ac 0.1  qv 0.15
            kl_lmm =  0.1   * self.clip_distillation_weight * self.compute_kl_loss(clean_frame_scale_scores_finegrained, teacher_frame_scores, frame_video_mask,
                                        0.2,mode='frame_score',query_labels=query_labels) 
            
            
        loss = clip_nce_loss + clip_trip_loss + frame_nce_loss + frame_trip_loss + kl_loss + qdl_loss + ot_loss +kl_lmm + MIL_loss*4e-3 + vib_loss*2.5e-4
            


        

        return loss, {"loss_overall": float(loss), 'clip_nce_loss': clip_nce_loss,
                      'clip_trip_loss': clip_trip_loss,
                      'frame_nce_loss': frame_nce_loss, 'frame_trip_loss': frame_trip_loss,'kl_loss': kl_loss, 'ot_loss':ot_loss, 'qdl_loss':qdl_loss,
                       'kl_lmm':kl_lmm, 'MIL_loss': MIL_loss*4e-3, 'vib_loss': vib_loss*2.5e-4
                      }
    def compute_kl_loss(self, predict, target, cnn_mask, temp, mode='batch_score', query_labels=None):
        if mode == 'batch_score':
            # t2v
            t2v_kl_loss = 0
            t2v_predict = F.log_softmax(predict / temp, dim=-1)
            t2v_target = F.softmax(target / temp, dim=-1)
            t2v_kl_loss = F.kl_div(t2v_predict, t2v_target, reduction='batchmean')

            # v2t
            v2t_kl_loss = 0
            v2t_predict = F.log_softmax(predict.t() / temp, dim=-1)
            v2t_target = F.softmax(target.t() / temp, dim=-1)
            v2t_kl_loss = F.kl_div(v2t_predict, v2t_target, reduction='batchmean')

            kl_loss = t2v_kl_loss + v2t_kl_loss

            return kl_loss
        else:
            predict = [predict[i, :, x] for i, x in enumerate(query_labels)]
            predict = torch.stack(predict)
            target = [target[i, :, x] for i, x in enumerate(query_labels)]
            target = torch.stack(target)

            cnn_mask = cnn_mask[query_labels]
            kl_loss = 0
            for i in range(predict.shape[0]):
                feat_len = torch.nonzero(cnn_mask[i] > 0).shape[0]
                predict_ = F.log_softmax(predict[i, :feat_len] / temp, dim=-1)
                target_ = F.softmax(target[i, :feat_len] / temp, dim=-1)
                kl_loss += F.kl_div(predict_, target_, reduction='sum')

            return kl_loss
    def fit_gmm(self, input_list, batch):


        query_labels = batch['text_labels']
        
        clip_scale_scores = input_list[0]
        clip_scale_scores_ = input_list[1]
        label_dict = input_list[2]
        frame_scale_scores = input_list[3]
        frame_scale_scores_ = input_list[4]



        clip_nce_loss_t2v, clip_nce_loss_v2t= self.clip_nce_criterion_gmm(query_labels, label_dict, clip_scale_scores_)
        clip_trip_loss_t2v,  clip_trip_loss_v2t= self.get_clip_triplet_loss(clip_scale_scores, query_labels, gmm=True)


        frame_nce_loss_t2v, frame_nce_loss_v2t = self.video_nce_criterion_gmm(query_labels, label_dict, frame_scale_scores_)
        if self.cfg['student_model_name'] == 'ms_sl_net':
            frame_trip_loss_t2v, frame_trip_loss_v2t = self.get_frame_trip_loss(frame_scale_scores, gmm = True)
        else:
            frame_trip_loss_t2v, frame_trip_loss_v2t = self.get_clip_triplet_loss(frame_scale_scores, query_labels, is_frame=True, gmm =True)

        
        return torch.concat((clip_nce_loss_t2v, clip_nce_loss_v2t), dim=0).detach().cpu().numpy(),\
    torch.concat((clip_trip_loss_t2v, clip_trip_loss_v2t.view(-1)), dim=0).detach().cpu().numpy(),\
    torch.concat((frame_nce_loss_t2v, frame_nce_loss_v2t), dim=0).detach().cpu().numpy(),\
    torch.concat((frame_trip_loss_t2v, frame_trip_loss_v2t), dim=0).detach().cpu().numpy()

    def get_clip_triplet_loss(self, query_context_scores, labels,is_frame=False, gmm=False):
        assert not torch.isnan(query_context_scores).any()
        assert not torch.isinf(query_context_scores).any()
        v2t_scores = query_context_scores.t()
        t2v_scores = query_context_scores
        labels = np.array(labels)

        # cal_v2t_loss
        # v2t_loss_ = 0
        v2t_loss = torch.zeros(v2t_scores.shape[0]).to(v2t_scores.device)
        for i in range(v2t_scores.shape[0]):
            pos_pair_scores = torch.mean(v2t_scores[i][np.where(labels == i)])


            neg_pair_scores, _ = torch.sort(v2t_scores[i][np.where(labels != i)[0]], descending=True)
            if self.cfg["use_hard_negative"]:
                sample_neg_pair_scores = neg_pair_scores[0]
            else:
                v2t_sample_max_idx = neg_pair_scores.shape[0]
                sample_neg_pair_scores = neg_pair_scores[
                    torch.randint(0, v2t_sample_max_idx, size=(1,)).to(v2t_scores.device)]
            if is_frame:
                if self.frame_trip_gmm != None:    
                    temp_loss = (self.trip_margin + sample_neg_pair_scores - pos_pair_scores).clamp(min=0).sum()
                    d = torch.from_numpy(noise_probability(self.frame_trip_gmm, temp_loss.detach().cpu().numpy())).float().to(temp_loss.device)
                    d_magrin = self.calculate_dynamic_margin(d, self.trip_margin, threshold=self.cfg["dynamic_margin_threshold"])
                    v2t_loss[i] = (d_magrin + sample_neg_pair_scores - pos_pair_scores).clamp(min=0).sum()
                    
                    
                else:  
                    v2t_loss[i] = (self.trip_margin + sample_neg_pair_scores - pos_pair_scores).clamp(min=0).sum()
                    if torch.isnan(v2t_loss[i]).any():
                        ipdb.set_trace()
            else:
                if self.clip_trip_gmm != None:    
                    temp_loss = (self.trip_margin + sample_neg_pair_scores - pos_pair_scores).clamp(min=0).sum()
                    d = torch.from_numpy(noise_probability(self.clip_trip_gmm, temp_loss.detach().cpu().numpy())).float().to(temp_loss.device)
                    d_magrin = self.calculate_dynamic_margin(d, self.trip_margin, threshold=self.cfg["dynamic_margin_threshold"])
                    v2t_loss[i] = (d_magrin + sample_neg_pair_scores - pos_pair_scores).clamp(min=0).sum()
                    
                   
                else:  
                    v2t_loss[i] = (self.trip_margin + sample_neg_pair_scores - pos_pair_scores).clamp(min=0).sum()
            
        # cal_t2v_loss
        text_indices = torch.arange(t2v_scores.shape[0]).to(t2v_scores.device)
        t2v_pos_scores = t2v_scores[text_indices, labels]
        mask_score = copy.deepcopy(t2v_scores.data)
        mask_score[text_indices, labels] = 999
        _, sorted_scores_indices = torch.sort(mask_score, descending=True, dim=1)
        t2v_sample_max_idx = min(1 + self.cfg["hard_pool_size"],
                                 t2v_scores.shape[1]) if self.cfg["use_hard_negative"] else t2v_scores.shape[1]
        sample_indices = sorted_scores_indices[
            text_indices, torch.randint(1, t2v_sample_max_idx, size=(t2v_scores.shape[0],)).to(t2v_scores.device)]

        t2v_neg_scores = t2v_scores[text_indices, sample_indices]

        if is_frame:
            if self.frame_trip_gmm != None:    
                temp_loss = (self.trip_margin + t2v_neg_scores - t2v_pos_scores).clamp(min=0)

                d = torch.from_numpy(noise_probability(self.frame_trip_gmm, temp_loss.detach().cpu().numpy())).float().to(temp_loss.device)
                d_magrin = self.calculate_dynamic_margin(d, self.trip_margin, threshold=self.cfg["dynamic_margin_threshold"])
                t2v_loss = (d_magrin + t2v_neg_scores - t2v_pos_scores).clamp(min=0)

                
            
            else:
                t2v_loss = (self.trip_margin + t2v_neg_scores - t2v_pos_scores).clamp(min=0)
        else:
            if self.clip_trip_gmm != None:    
                temp_loss = (self.trip_margin + t2v_neg_scores - t2v_pos_scores).clamp(min=0)

                d = torch.from_numpy(noise_probability(self.clip_trip_gmm, temp_loss.detach().cpu().numpy())).float().to(temp_loss.device)
                d_magrin = self.calculate_dynamic_margin(d, self.trip_margin, threshold=self.cfg["dynamic_margin_threshold"])
                t2v_loss = (d_magrin + t2v_neg_scores - t2v_pos_scores).clamp(min=0)
                
        
            else:
                t2v_loss = (self.trip_margin + t2v_neg_scores - t2v_pos_scores).clamp(min=0)
        
        if gmm:
            return t2v_loss,  v2t_loss
        
        
        return t2v_loss.sum() / len(t2v_scores) + v2t_loss.sum() / len(v2t_scores)

    def get_frame_trip_loss(self, query_context_scores, gmm=False):
        """ ranking loss between (pos. query + pos. video) and (pos. query + neg. video) or (neg. query + pos. video)
        Args:
            query_context_scores: (N, N), cosine similarity [-1, 1],
                Each row contains the scores between the query to each of the videos inside the batch.
        """

        bsz = len(query_context_scores)

        diagonal_indices = torch.arange(bsz).to(query_context_scores.device)
        pos_scores = query_context_scores[diagonal_indices, diagonal_indices]  # (N, )
        query_context_scores_masked = copy.deepcopy(query_context_scores.data)
        # impossibly large for cosine similarity, the copy is created as modifying the original will cause error
        query_context_scores_masked[diagonal_indices, diagonal_indices] = 999
        pos_query_neg_context_scores = self.get_neg_scores(query_context_scores, query_context_scores_masked)
        neg_query_pos_context_scores = self.get_neg_scores(query_context_scores.transpose(0, 1),
                                                           query_context_scores_masked.transpose(0, 1))
        loss_neg_ctx = self.get_ranking_loss(pos_scores, pos_query_neg_context_scores)
        loss_neg_q = self.get_ranking_loss(pos_scores, neg_query_pos_context_scores)
        if gmm:
            loss_neg_ctx = self.get_ranking_loss_gmm(pos_scores, pos_query_neg_context_scores, self.trip_margin)
            loss_neg_q = self.get_ranking_loss_gmm(pos_scores, neg_query_pos_context_scores, self.trip_margin)
            return loss_neg_ctx, loss_neg_q

        if self.frame_trip_gmm != None:
            temp_loss_neg_ctx = self.get_ranking_loss_gmm(pos_scores, pos_query_neg_context_scores, self.trip_margin)
            d = torch.from_numpy(noise_probability(self.frame_trip_gmm, temp_loss_neg_ctx.detach().cpu().numpy())).float().to(temp_loss_neg_ctx.device)
            d_magrin = self.calculate_dynamic_margin(d, self.trip_margin, threshold=self.cfg["dynamic_margin_threshold"])
            loss_neg_ctx = self.get_ranking_loss_gmm(pos_scores, pos_query_neg_context_scores, d_magrin)


            
            temp_loss_neg_q = self.get_ranking_loss_gmm(pos_scores, neg_query_pos_context_scores, self.trip_margin)
            d = torch.from_numpy(noise_probability(self.frame_trip_gmm, temp_loss_neg_q.detach().cpu().numpy())).float().to(temp_loss_neg_q.device)
            d_magrin = self.calculate_dynamic_margin(d, self.trip_margin, threshold=self.cfg["dynamic_margin_threshold"])
            loss_neg_q = self.get_ranking_loss_gmm(pos_scores, neg_query_pos_context_scores, d_magrin)
            
            
            result1 = loss_neg_ctx 
            result2 = loss_neg_q
            return result1.sum()/len(pos_scores) + result2.sum()/len(pos_scores)
        
        return loss_neg_ctx + loss_neg_q

    def get_neg_scores(self, scores, scores_masked):
        """
        scores: (N, N), cosine similarity [-1, 1],
            Each row are scores: query --> all videos. Transposed version: video --> all queries.
        scores_masked: (N, N) the same as scores, except that the diagonal (positive) positions
            are masked with a large value.
        """

        bsz = len(scores)
        batch_indices = torch.arange(bsz).to(scores.device)

        _, sorted_scores_indices = torch.sort(scores_masked, descending=True, dim=1)

        sample_min_idx = 1  # skip the masked positive

        sample_max_idx = min(sample_min_idx + self.cfg["hard_pool_size"], bsz) if self.cfg["use_hard_negative"] else bsz

        # sample_max_idx = 2

        # (N, )
        sampled_neg_score_indices = sorted_scores_indices[batch_indices, torch.randint(sample_min_idx, sample_max_idx,
                                                                                       size=(bsz,)).to(scores.device)]

        sampled_neg_scores = scores[batch_indices, sampled_neg_score_indices]  # (N, )
        return sampled_neg_scores

    def get_ranking_loss(self, pos_score, neg_score):
        """ Note here we encourage positive scores to be larger than negative scores.
        Args:
            pos_score: (N, ), torch.float32
            neg_score: (N, ), torch.float32
        """
        return torch.clamp(self.trip_margin + neg_score - pos_score, min=0).sum() / len(pos_score)

    def get_ranking_loss_gmm(self, pos_score, neg_score, margin=0.2):
        """ Note here we encourage positive scores to be larger than negative scores.
        Args:
            pos_score: (N, ), torch.float32
            neg_score: (N, ), torch.float32
        """
        return torch.clamp(margin + neg_score - pos_score, min=0)
    
    def calculate_dynamic_margin(self, distance, base_margin=0.2, temperature=1, threshold=0.03):
        dynamic_margin = base_margin * (1 + torch.exp(temperature * (distance)))
        margin = torch.where(distance <= threshold, base_margin, dynamic_margin)
        return margin

    @staticmethod
    def get_sim_scores(modularied_query, context_feat, mask=None):
        """ Calculate video2query scores for each pair of video and query inside the batch. cosine sim
        Args:
            modularied_query: (N, D)
            context_feat: (N, L, D), output of the first transformer encoder layer
            context_mask: (N, L)
        Returns:
            context_query_scores: (N, N)  score of each query w.r.t. each video inside the batch,
                diagonal positions are positive. used to get negative samples.
        """
        modularied_query = F.normalize(modularied_query, dim=-1)
        context_feat = F.normalize(context_feat, dim=-1)
        if mask is None:
            clip_level_query_context_scores = torch.einsum("md,nld->mln", modularied_query, context_feat)  # (N, L, N)
        else:
            clip_level_query_context_scores = torch.einsum("md,nld->mln", modularied_query, context_feat)
            mask = mask.transpose(0, 1).unsqueeze(0)
            clip_level_query_context_scores = mask_logits(clip_level_query_context_scores, mask)

        query_context_scores, indices = torch.max(clip_level_query_context_scores,
                                                  dim=1)  # (N, N) diagonal positions are positive pairs
        return query_context_scores, clip_level_query_context_scores
    
def mask_logits(target, mask):
    return target * mask + (1 - mask) * (-1e10)


def calculate_entropy(clip_scale_scores):
    
    probabilities = F.softmax(clip_scale_scores, dim=1)
    
    entropy = -torch.sum(probabilities * torch.log(probabilities + 1e-10), dim=1)
    
   
    N = clip_scale_scores.shape[1]  
    normalized_entropy = entropy / torch.log(torch.tensor(N, dtype=torch.float32))
    
    return normalized_entropy


def noise_probability(gmm, losses, nan_as_noise=True):
    
    losses = np.asarray(losses)

    is_valid = np.isfinite(losses)
    valid_losses = losses[is_valid]

    
    if valid_losses.size == 0:
        fill_val = 1.0 if nan_as_noise else 0.0
        return np.full_like(losses, fill_val, dtype=np.float32)

    
    min_val, max_val = valid_losses.min(), valid_losses.max()
    if max_val > min_val:
        valid_losses = (valid_losses - min_val) / (max_val - min_val)
    else:
        valid_losses = np.zeros_like(valid_losses)

  
    valid_losses = valid_losses.reshape(-1, 1)
    probas = gmm.predict_proba(valid_losses)
    noise_column = gmm.means_.argmax()
    valid_noise_proba = probas[:, noise_column]

    result = np.ones_like(losses, dtype=np.float32) if nan_as_noise else np.zeros_like(losses, dtype=np.float32)
    result[is_valid] = valid_noise_proba

    return result

def original_np(gmm, losses):
    if losses.size > 1:
        losses = (losses - losses.min()) / (losses.max() - losses.min())
    probas = gmm.predict_proba(losses.reshape(-1, 1))
    return probas[:, gmm.means_.argmax()]


def clean_probability(_model, losses):
    if losses.size > 1:
        losses = (losses - losses.min()) / (losses.max() - losses.min())
    
    probas = _model.predict_proba(losses.reshape(-1, 1))
    noise_proba = probas[:, _model.means_.argmin()]
 
    return noise_proba
