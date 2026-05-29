import os
import time
import json
import argparse
from collections import defaultdict

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
import wandb
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
from torch_scatter import scatter_add
from utils.loss import bce_loss
from utils.setup import set_seed, create_logger, prepare_batch
from utils.mil_dataset import MILDataset, collate_fn
from PathISE.model.mil_model import MilPathScorer
from utils.file_utils import get_metaqa_hop
from data_process.emb import get_relation_emb_dict

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
SCORE_TYPES = ['logit', 'softmax_attn', 'attn']
TOP_KS = [1, 2, 3]

@torch.no_grad()
def eval(eval_dataloader, model, epoch):

    model.eval()

    select_path_f1_list = defaultdict(lambda: defaultdict(list))
    select_path_recall_list = defaultdict(lambda: defaultdict(list))

    all_raw_path_score_list = []
    eval_dataset = eval_dataloader.dataset

    sample_idx = 0
    for batch in tqdm(eval_dataloader, desc="Evaluating Train Set Path Scores"):

        qids, q_embs, paths_rel_ids, paths_step_masks, \
            pos_batch_ids, pos_path_indices, pos_path_bag_ids, \
                num_bags, num_paths = prepare_batch(batch, device)
        
        all_scores, _, bag_offsets, attn_w, alpha = model(
            q_embs, paths_rel_ids, paths_step_masks,
            pos_batch_ids, pos_path_indices, pos_path_bag_ids, num_bags
        )

        batch_size = q_embs.size(0)

        for b_idx in range(batch_size):
            
            sample_data = eval_dataset.processed_data_list[sample_idx]
            assert qids[b_idx] == sample_data['id']

            pos_path_infos = sample_data['pos_path_infos']

            sample_pos_mask = (pos_batch_ids == b_idx)
            if not sample_pos_mask.any():
                sample_idx += 1
                continue

            s_indices = pos_path_indices[sample_pos_mask].cpu().tolist()
            s_logits = all_scores[b_idx, s_indices].cpu().tolist()
            s_attn = attn_w[sample_pos_mask].cpu().tolist()
            s_alpha = alpha[sample_pos_mask].cpu().tolist()

            raw_path_score = {
                'id': sample_data['id'],
                'epoch': epoch,
                'logit': s_logits,
                'attn': s_attn,
                'softmax_attn': s_alpha,
                'pos_indices': s_indices,
                'pos_path_infos': [pos_path_infos[p_idx] for p_idx in s_indices],
                'question': sample_data.get('question'),
                'start_entity': sample_data.get('start_entity')
            }
            all_raw_path_score_list.append(raw_path_score)

            pos_path_score_dict = {}
            
            for i_pos in range(len(s_indices)):
                p_idx = s_indices[i_pos]
                if p_idx not in pos_path_score_dict:
                    pos_path_score_dict[p_idx] = {
                        'logit': s_logits[i_pos],
                        'attn': s_attn[i_pos],
                        'softmax_attn': s_alpha[i_pos],
                        'f1': pos_path_infos[p_idx]['f1'],
                        'recall': pos_path_infos[p_idx]['recall']
                    }
                else:
                    pos_path_score_dict[p_idx]['softmax_attn'] = max(pos_path_score_dict[p_idx]['softmax_attn'], s_alpha[i_pos])

            pos_path_score_list = list(pos_path_score_dict.values())

            for score_type in SCORE_TYPES:
                if not pos_path_score_list: continue
                
                sorted_list = sorted(pos_path_score_list, key=lambda x: x[score_type], reverse=True)
                for k in TOP_KS:
                    top_k = sorted_list[:k]
                    select_path_f1_list[score_type][k].append(max(p['f1'] for p in top_k))
                    select_path_recall_list[score_type][k].append(max(p['recall'] for p in top_k))
                
            sample_idx += 1

    avg_f1 = {st: {k: (sum(select_path_f1_list[st][k]) / len(select_path_f1_list[st][k]) if select_path_f1_list[st][k] else 0) for k in TOP_KS} for st in SCORE_TYPES}
    avg_recall = {st: {k: (sum(select_path_recall_list[st][k]) / len(select_path_recall_list[st][k]) if select_path_recall_list[st][k] else 0) for k in TOP_KS} for st in SCORE_TYPES}

    return all_raw_path_score_list, avg_f1, avg_recall



if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', '-d', type=str, choices=['webqsp', 'cwq', 'metaqa-1-hop', 'metaqa-2-hop', 'metaqa-3-hop'], help='Dataset name')
    parser.add_argument('--num_epochs', '-e', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--num_workers', type=int, default=1, help='Number of worker processes for data loading')
    parser.add_argument('--train_batch_size', type=int, default=8, help='Batch size for training')
    parser.add_argument('--eval_batch_size', type=int, default=8, help='Batch size for training')
    parser.add_argument('--learning_rate', '-lr', type=float, default=1e-4, help='Learning rate for optimizer')

    parser.add_argument('--text_encoder_name', type=str, default='gte-large-en-v1.5', help='Name of the text encoder for question embedding')
    parser.add_argument('--output_dir', type=str, default='output/pathmil', help='Base directory for saving outputs (logs, checkpoints, etc.)')
    parser.add_argument('--schedule_type', type=str, default='linear', choices=['linear', 'cosine', 'none'], help='Type of learning rate schedule to use (if not disabled)')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden dimension size for the model')
    args = parser.parse_args()

    set_seed(42)

    # --- Logger ---
    time_str = time.strftime('%m%d-%H:%M:%S', time.localtime())
    exp_dir = os.path.join(args.output_dir, f'{args.dataset}_{time_str}')

    if not os.path.exists(exp_dir):
        os.makedirs(exp_dir)

    logger = create_logger(os.path.join(exp_dir, 'train.log'))
    wandb.init(
        project=f'MIL-Estimator', 
        name=exp_dir.split('/')[-1], 
        config=vars(args), 
        dir=exp_dir, 
    )

    # Save args
    with open(f'{exp_dir}/args.json', 'w') as f:
        json.dump(vars(args), f, indent=4)

    logger.info("--- Experiment Configuration ---")
    for attr, value in sorted(vars(args).items()):
        logger.info(f"{attr.upper()}={value}")
    logger.info("-" * 20)

    if args.dataset == "webqsp":
        max_rel_path_length = 2
    elif args.dataset == "cwq":
        max_rel_path_length = 3
    elif "metaqa" in args.dataset:
        max_rel_path_length = get_metaqa_hop(args.dataset)
    
    train_dataset = MILDataset(
        args.dataset, 
        'train', 
        logger, 
        max_rel_path_length,
        args.text_encoder_name, 
        args.undirected,
    )

    train_dataloader = DataLoader(train_dataset, batch_size=args.train_batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_fn)

    train_pos_dataset = MILDataset(
        args.dataset, 
        'train', 
        logger, 
        max_rel_path_length,
        args.text_encoder_name, 
        args.undirected,
        include_neg_paths=False,
    )

    train_pos_dataloader = DataLoader(train_pos_dataset, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)


    relation_emb_dict = get_relation_emb_dict(args.dataset, args.text_encoder_name)
    relation_matrix = torch.stack(list(relation_emb_dict.values()))

    model = MilPathScorer(
        max_path_length=max_rel_path_length,
        relation_matrix=relation_matrix,
        hidden_dim=args.hidden_dim,
    ).to(device)

    print('Starting training...')
    logger.info(f'Model initialized with {sum(p.numel() for p in model.parameters() if p.requires_grad)} parameters.')
    logger.info(f'Number of trianing epochs: {args.num_epochs}')
    logger.info(f"Number of batches per epoch: {len(train_dataloader)}")

    tau_params = [p for n, p in model.named_parameters() if 'log_tau' in n]
    base_params = [p for n, p in model.named_parameters() if 'log_tau' not in n]
    optimizer = AdamW([
        {'params': base_params},
        {'params': tau_params, 'lr': args.learning_rate * 10, 'weight_decay': 0.0},
    ], lr=args.learning_rate)

    # Use linear schedule unconditionally
    schedular = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * args.num_epochs * len(train_dataloader)),
        num_training_steps=args.num_epochs * len(train_dataloader)
    )

    best_recall = {st: {k: 0.0 for k in TOP_KS} for st in SCORE_TYPES}

    raw_path_score_list, avg_f1, avg_recall = eval(train_pos_dataloader, model, 0)
    for score_type in SCORE_TYPES:
        for k in TOP_KS:
            if avg_recall[score_type][k] > best_recall[score_type][k]:
                best_recall[score_type][k] = avg_recall[score_type][k]

    logger.info(f"Before-Training - Train Positives Eval - F1: {avg_f1}, Recall: {avg_recall}")
    wandb.log({f"eval/{st}_train_pos_f1_top{k}": avg_f1[st][k] for st in SCORE_TYPES for k in TOP_KS})
    wandb.log({f"eval/{st}_train_pos_recall_top{k}": avg_recall[st][k] for st in SCORE_TYPES for k in TOP_KS})

    # --- Main Training Loop ---
    for epoch in range(1, args.num_epochs + 1):

        model.train()
        epoch_loss = 0.0

        for batch in tqdm(train_dataloader, desc=f"Epoch {epoch}/{args.num_epochs}"):

            qids, q_embs, paths_rel_ids, paths_step_masks, \
                pos_batch_ids, pos_path_indices, pos_path_bag_ids, \
                    num_bags, num_paths = prepare_batch(batch, device)

            all_scores, bag_scores_global, bag_offsets, pos_path_attn_weights, softmax_pos_path_attn_weights = model(
                q_embs, paths_rel_ids, paths_step_masks,
                pos_batch_ids, pos_path_indices, pos_path_bag_ids, num_bags
            )

            # --- Loss ---
            loss = bce_loss(
                bag_scores_global, all_scores,
                pos_batch_ids, pos_path_indices,
                num_paths, bag_offsets, num_bags,
                weighted=False, reduction="mean",
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if schedular is not None:
                schedular.step()

            epoch_loss += loss.item()

            # removed attention entropy / top1 mass bookkeeping per request

            log_payload = {"train/step_loss": float(loss.detach().item())}
            if schedular is not None:
                log_payload["lr"] = schedular.get_last_lr()[0]
            wandb.log(log_payload)

        avg_epoch_loss = epoch_loss / len(train_dataloader)
        logger.info(f"Epoch {epoch} - Average Loss: {avg_epoch_loss:.4f}")
        epoch_log = {"epoch": epoch, "train/epoch_loss": avg_epoch_loss}
        wandb.log(epoch_log)

        # --- Evaluation on Train Positives ---
        raw_path_score_list, avg_f1, avg_recall = eval(train_pos_dataloader, model, epoch)
        logger.info(f"Epoch {epoch} - Train Positives Eval - F1: {avg_f1}, Recall: {avg_recall}")
        for score_type in SCORE_TYPES:
            for k in TOP_KS:
                # Only consider Recall for improvement
                if avg_recall[score_type][k] > best_recall[score_type][k]:
                    best_recall[score_type][k] = avg_recall[score_type][k]
                    # save model
                    torch.save(model.state_dict(), os.path.join(exp_dir, f'{score_type}_recall_top{k}_model.pt'))
                    logger.info(f"New best model saved for {score_type} Recall@top{k} with score {best_recall[score_type][k]:.4f}")

                    top5_path_file = os.path.join(exp_dir, f'{score_type}_recall_top{k}_top5_paths_epoch{epoch}.jsonl')
                    with open(top5_path_file, 'w') as outf:
                        for sample in raw_path_score_list:
                            sid = sample['id']
                            qtext = sample.get('question')
                            start_ent = sample.get('start_entity')
                            entries = []
                            for i_idx in range(len(sample['pos_path_infos'])):
                                pinfo = sample['pos_path_infos'][i_idx]
                                raw_path = pinfo.get('path', [])

                                try:
                                    rel_names = [train_pos_dataloader.dataset.all_relations[r] for r in raw_path]
                                except Exception:
                                    rel_names = [str(r) for r in raw_path]
                                entries.append({
                                    'pos_index': sample['pos_indices'][i_idx],
                                    'softmax_attn': sample['softmax_attn'][i_idx],
                                    'attn': sample['attn'][i_idx],
                                    'path': rel_names,
                                    'recall': pinfo.get('recall')
                                })
                            # sort by softmax_attn desc then attn desc
                            entries_sorted = sorted(entries, key=lambda x: (x['softmax_attn'], x['attn']), reverse=True)
                            top_ranked_paths = [e['path'] for e in entries_sorted[:5]]
                            outf.write(json.dumps({'id': sid, 'question': qtext, 'start_entity': start_ent, 'paths': top_ranked_paths}) + '\n')

        wandb.log({f"eval/{st}_train_pos_f1_top{k}": avg_f1[st][k] for st in SCORE_TYPES for k in TOP_KS})
        wandb.log({f"eval/{st}_train_pos_recall_top{k}": avg_recall[st][k] for st in SCORE_TYPES for k in TOP_KS})

    torch.save(model.state_dict(), os.path.join(exp_dir, 'final_model.pt'))
    logger.info(f"Final model saved to {os.path.join(exp_dir, 'final_model.pt')}")
    
    wandb.finish()



        
            







