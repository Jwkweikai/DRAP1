import logging
import os
import sys
import argparse
from datetime import datetime
from tqdm import tqdm
import pandas as pd  

import torch
from torch.utils.data import DataLoader

from dataset_v2 import MyData, custom_collate_fn
from predict_model_zhishu_gaosi_v2_vit import RRCP_Model as my_model  
import numpy as np
import setproctitle
import torch.distributions as D
import math 
import pickle

BLUE = '\033[94m'
ENDC = '\033[0m'

def mixture_nll(pi_logits, lambda_, mu, sigma, y_true):
    B = y_true.shape[0]
    y = y_true.view(B, 1)


    exp_dist = D.Exponential(rate=lambda_.view(-1))
    log_prob_exp = exp_dist.log_prob(y.view(-1)).view(B, 1)

    log_prob_norms = []
    K = mu.shape[1]

    for k in range(K):
        normal = D.Normal(loc=mu[:, k], scale=sigma[:, k])
        prob_long = 1 - normal.cdf(torch.zeros_like(mu[:, k]))
        logp = normal.log_prob(y.view(-1)) - torch.log(prob_long + 1e-6)
        log_prob_norms.append(logp.view(B, 1))

    log_prob_all = torch.cat([log_prob_exp] + log_prob_norms, dim=1)  # [B, K+1]

    log_mix = torch.log_softmax(pi_logits, dim=1)

    total_log_prob = torch.logsumexp(log_mix + log_prob_all, dim=1)
    nll_loss = -torch.mean(total_log_prob)


    mix_probs = torch.softmax(pi_logits, dim=1)
    entropy = torch.sum(mix_probs * torch.log(mix_probs + 1e-6), dim=1).mean()

    return nll_loss, entropy

def compute_pred(pi_logits, lambda_, mu, sigma):

    pi = torch.softmax(pi_logits, dim=1)   # [B, K+1]

    B, K = mu.shape


    exp_mean = 1.0 / (lambda_.view(-1, 1) + 1e-6)   # [B, 1]


    eps = 1e-8
    alpha = -mu / (sigma + eps)                      # [B, K]
    phi = torch.exp(-0.5 * alpha**2) / math.sqrt(2 * math.pi)
    Phi = 0.5 * (1 + torch.erf(alpha / math.sqrt(2)))

    trunc_norm_mean = mu + sigma * (phi / (1 - Phi + eps))   # [B, K]


    comp_means = torch.cat([exp_mean, trunc_norm_mean], dim=1)  # [B, K+1]


    pred_value = torch.sum(pi * comp_means, dim=1, keepdim=True)  # [B,1]

    return pred_value

def compute_variance_and_confidence(pi_logits, lambda_, mu, sigma, eps=1e-8):

    pi = torch.softmax(pi_logits, dim=1)                # [B, K+1]
    B, K = mu.shape
    eps = 1e-8


    exp_mean = 1.0 / (lambda_ + eps)                    # [B, 1]
    exp_var  = 1.0 / (lambda_**2 + eps)                 # [B, 1]


    gauss_mean = mu                                      # [B, K]
    gauss_var  = sigma**2                                # [B, K]


    comp_means = torch.cat([exp_mean, gauss_mean], dim=1)  # [B, K+1]
    comp_vars  = torch.cat([exp_var,  gauss_var],  dim=1)  # [B, K+1]


    mix_mean = torch.sum(pi * comp_means, dim=1, keepdim=True)  # [B,1]

  
    var_within = torch.sum(pi * comp_vars, dim=1)              # [B]

    var_between = torch.sum(pi * (comp_means - mix_mean)**2, dim=1)  # [B]
    total_var = var_within + var_between                        # [B]


    confidence = torch.exp(-total_var)                          # [B]

    return total_var, confidence


def seed_init(seed):
    seed = int(seed)
    import random
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def setup_logger():
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    return logger


def compute_variance_and_confidence(pi_logits, lambda_, mu, sigma, eps=1e-8):

    pi = torch.softmax(pi_logits, dim=1)                # [B, K+1]
    B, K = mu.shape
    eps = 1e-8


    exp_mean = 1.0 / (lambda_ + eps)                    # [B, 1]
    exp_var  = 1.0 / (lambda_**2 + eps)                 # [B, 1]


    gauss_mean = mu                                      # [B, K]
    gauss_var  = sigma**2                                # [B, K]


    comp_means = torch.cat([exp_mean, gauss_mean], dim=1)  # [B, K+1]
    comp_vars  = torch.cat([exp_var,  gauss_var],  dim=1)  # [B, K+1]


    mix_mean = torch.sum(pi * comp_means, dim=1, keepdim=True)  # [B,1]


    var_within = torch.sum(pi * comp_vars, dim=1)              # [B]
  
    var_between = torch.sum(pi * (comp_means - mix_mean)**2, dim=1)  # [B]
    total_var = var_within + var_between                        # [B]


    confidence = torch.exp(-total_var)                          # [B]

    return total_var, confidence

def generate_pseudo_labels_for_dataset(args, model, dataset_type, device, logger):

    model.eval()
    
  
    data_path = os.path.join(args.dataset_path, args.dataset_id, f'{dataset_type}222.pkl')
    if not os.path.exists(data_path):

        return None
    

    try:
        original_data = pd.read_pickle(data_path) 
    except Exception as e:
        with open(data_path, 'rb') as f:
            original_data = pickle.load(f)

    if not isinstance(original_data, pd.DataFrame):
        original_data = pd.DataFrame(original_data)
    

    if 'image_id' not in original_data.columns:

        return None
    original_data['image_id'] = original_data['image_id'].astype(str).str.strip()
    original_ids = original_data['image_id'].tolist() 
    

    dataset = MyData(args.retrieval_num, data_path)

    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        collate_fn=custom_collate_fn,
        shuffle=False, 
        num_workers=0,  
        pin_memory=True,
        drop_last=False 
    )
    
    
    all_preds = []
    all_confs = []          
    all_image_ids = []
    

    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc=f'00{dataset_type}'):

            try:
                batch_image_ids = batch[-1]
                batch_image_ids = [str(id).strip() for id in batch_image_ids]
            except Exception as e:
                logger.error(f"{str(e)}")
                return None
            
            model_inputs = batch[:-1]
            model_inputs = [
                item.to(device) if isinstance(item, torch.Tensor) else item
                for item in model_inputs
            ]
            
            mean_pooling_vec, merge_text_vec, retrieved_visual_feature_embedding_cls, \
            retrieved_textual_feature_embedding, retrieved_label_list, label = model_inputs


            pi_logits, lambda_, mu, sigma, _ = model.forward(
                mean_pooling_vec, merge_text_vec,
                retrieved_visual_feature_embedding_cls,
                retrieved_textual_feature_embedding,
                retrieved_label_list
            )


            pred_value = compute_pred(pi_logits, lambda_, mu, sigma)
            

            total_var, confidence = compute_variance_and_confidence(pi_logits, lambda_, mu, sigma)
            

            all_preds.extend(pred_value.cpu().numpy().reshape(-1))
            all_confs.extend(confidence.cpu().numpy().reshape(-1))
            all_image_ids.extend(batch_image_ids)
    

    logger.info(f"{dataset_type}")
    if len(all_image_ids) != len(original_ids):
        logger.warning(f"{dataset_type}({len(all_image_ids)}) ({len(original_ids)})")
        min_len = min(len(all_image_ids), len(original_ids))
        all_image_ids = all_image_ids[:min_len]
        all_preds = all_preds[:min_len]
        all_confs = all_confs[:min_len]
    

    check_len = min(10, len(all_image_ids), len(original_ids))
    if all_image_ids[:check_len] == original_ids[:check_len]:
        logger.info(f" {dataset_type}{check_len}")
    else:


        pred_map = dict(zip(all_image_ids, all_preds))
        conf_map = dict(zip(all_image_ids, all_confs))
        aligned_preds = [pred_map.get(id, np.nan) for id in original_ids]
        aligned_confs = [conf_map.get(id, np.nan) for id in original_ids]
        all_image_ids = original_ids
        all_preds = aligned_preds
        all_confs = aligned_confs
    

    pseudo_data = pd.DataFrame({
        'image_id': all_image_ids,
        'pseudo_label': np.array(all_preds, dtype=np.float32),
        'confidence': np.array(all_confs, dtype=np.float32)
    })
    

    pseudo_data['_original_idx'] = pseudo_data['image_id'].map(
        {id: idx for idx, id in enumerate(original_ids)}
    )
    pseudo_data = pseudo_data.sort_values(by='_original_idx', na_position='last')\
                            .drop(columns=['_original_idx'])\
                            .reset_index(drop=True)
    

    pseudo_save_path = os.path.join(args.dataset_path, args.dataset_id, f'{dataset_type}_pseudo_labels.pkl')
    pseudo_data.to_pickle(pseudo_save_path)
    

    valid_preds = [p for p in all_preds if not np.isnan(p)]
    valid_confs = [c for c in all_confs if not np.isnan(c)]

    
    return pseudo_save_path
def main():
    parser = argparse.ArgumentParser()


    parser.add_argument('--seed', default='2024', type=str)
    parser.add_argument('--device', default='cuda:0', type=str)
    parser.add_argument('--batch_size', default=64, type=int)


    parser.add_argument('--dataset_id', default='ICIP', type=str)
    parser.add_argument('--dataset_path', default=r'./datasets', type=str)
    parser.add_argument('--retrieval_num', default=500, type=int)


    parser.add_argument('--model_weight_path', required=True, type=str, 
                        help='saved_models/train_skapp_all_items_INS_500_MAE_2026-02-12_11-27-36/trained_model/model_7.pth')
    parser.add_argument('--model_id', default='skapp_all_items', type=str)

    args = parser.parse_args()


    seed_init(args.seed)
    logger = setup_logger()
    device = torch.device(args.device)




    try:
        model = my_model(retrieval_num=args.retrieval_num).to(device)

        state_dict = torch.load(args.model_weight_path, map_location=device)
        model.load_state_dict(state_dict, strict=False) 

    except Exception as e:

        sys.exit(1)


    dataset_types = ['train', 'valid', 'test']
    for dtype in dataset_types:
        generate_pseudo_labels_for_dataset(args, model, dtype, device, logger)



if __name__ == '__main__':
    setproctitle.setproctitle('Generate_Pseudo_Labels_ICIP')  
    main()