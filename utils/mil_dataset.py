from torch.utils.data import Dataset
from data_process.emb import get_question_emb_dict, get_relation_emb_dict
import torch
from tqdm import tqdm
import json
from utils.file_utils import load_all_relations
        

class MILDataset(Dataset):
    def __init__(self, dataset_name, split, logger, max_path_length, text_encoder_name, undirected=False, skip_no_ans=True, include_neg_paths=True):
        
        self.processed_data_list = []
        self.max_path_length = max_path_length
        self.split = split
        self.dataset_name = dataset_name
        self.text_encoder_name = text_encoder_name
        
        self.all_relations = load_all_relations(dataset_name)

        num_skipped = 0
        num_all_path_list = []
        num_pos_path_list = []

        print(f"Loading {split} data for {dataset_name} dataset...")

        if dataset_name == 'cwq' and split == 'train':
            path_data_filename = f'data/mil_path_data/{dataset_name}/{split}_ns.jsonl'
        else:
            path_data_filename = f'data/mil_path_data/{dataset_name}/{split}.jsonl'

        if undirected:
            path_data_filename = path_data_filename.replace(".jsonl", "_undirected.jsonl")

        with open(path_data_filename, 'r') as f:
            data_list = [json.loads(line.strip()) for line in f]

        for sample in tqdm(data_list, desc=f"Processing {split} data"):

            id = sample['id']
            question = sample['question']
            a_entity_list = sample['a_entity_list']
            path_data_list = sample['path_data']

            if len(a_entity_list) == 0 and skip_no_ans:
                logger.info(f"Skipping sample {id} with no answer entities in graph.")
                num_skipped += 1
                continue
            
            for path_data in path_data_list:
                start_entity = path_data['q_entity']
                all_paths = []
                pos_path_indices = []
                pos_path_a_entity_ids = []

                # add positive paths
                for i, pos_path_info in enumerate(path_data['pos_path_infos']):
                    path = pos_path_info['path']
                    all_paths.append(path)
                    for a_entity_id in pos_path_info['hit_a_entity_id_list']:
                        pos_path_indices.append(i)
                        pos_path_a_entity_ids.append(a_entity_id)

                if split == 'train' and len(all_paths) == 0:
                    num_skipped += 1
                    logger.info(f"Skipping sample {id} with no positive paths in training.")
                    continue

                num_pos_path_list.append(len(all_paths))

                if include_neg_paths:
                # add negative paths
                    for neg_path in path_data['neg_paths']:
                        if len(neg_path) < 1:
                            continue
                        all_paths.append(neg_path)
                    
                    num_all_path_list.append(len(all_paths))

                if len(all_paths) == 0:
                    num_skipped += 1
                    logger.info(f"Skipping sample {id} with no paths.")
                    continue

                self.processed_data_list.append({
                    'id': id,
                    'question': question,
                    'a_entity_list': a_entity_list,
                    'start_entity': start_entity,
                    'all_paths': all_paths,
                    'pos_path_indices': pos_path_indices,
                    'pos_path_a_entity_ids': pos_path_a_entity_ids,
                    'pos_path_infos': path_data['pos_path_infos'],
                    "undirected": path_data.get("undirected", False)
                })

        print(f"Loaded {len(self.processed_data_list)} samples for {split} split.")

        self.question_emb_dict = get_question_emb_dict(dataset_name, text_encoder_name, split)
        
        logger.info(f"Skipped {num_skipped} samples during {split} data loading.")
        logger.info(f"Number of positive paths per sample: min={min(num_pos_path_list) if len(num_pos_path_list)>0 else 0}, max={max(num_pos_path_list) if len(num_pos_path_list)>0 else 0}, avg={sum(num_pos_path_list)/len(num_pos_path_list) if len(num_pos_path_list)>0 else 0:.2f}")
        logger.info(f"Number of all paths per sample: min={min(num_all_path_list) if len(num_all_path_list)>0 else 0}, max={max(num_all_path_list) if len(num_all_path_list)>0 else 0}, avg={sum(num_all_path_list)/len(num_all_path_list) if len(num_all_path_list)>0 else 0:.2f}")
        logger.info("=" * 20)

    def __len__(self):
        return len(self.processed_data_list)
    
    def __getitem__(self, idx):
        sample = self.processed_data_list[idx]
        paths_rel_ids_list = []
        paths_step_masks_list = []
        
        for path in sample['all_paths']:

            padding_idx = len(self.all_relations) 
            p_ids = path[:self.max_path_length]
            mask = [1] * len(p_ids)
            
            while len(p_ids) < self.max_path_length:
                p_ids.append(padding_idx)
                mask.append(0)
                
            paths_rel_ids_list.append(torch.tensor(p_ids, dtype=torch.long))
            paths_step_masks_list.append(torch.tensor(mask, dtype=torch.bool))

        reachable_a_entity_ids = sorted(list(set(sample['pos_path_a_entity_ids'])))
        a_entity_id_to_bag_idx = {ent_id: i for i, ent_id in enumerate(reachable_a_entity_ids)}
        pos_path_bag_ids = [a_entity_id_to_bag_idx[ent_id] for ent_id in sample['pos_path_a_entity_ids']] 

        return {
            'id': sample['id'],
            'question_emb': self.question_emb_dict[sample['id']],
            'a_entity_list': sample['a_entity_list'],
            'paths_rel_ids': torch.stack(paths_rel_ids_list),
            'paths_step_masks': torch.stack(paths_step_masks_list),
            'pos_path_indices': torch.tensor(sample['pos_path_indices'], dtype=torch.long),
            'pos_path_bag_ids': torch.tensor(pos_path_bag_ids, dtype=torch.long),
            'num_bags': torch.tensor(len(reachable_a_entity_ids), dtype=torch.long)
        }
    
    

def collate_fn(batch):

    B = len(batch)
    qids = [b["id"] for b in batch]
    q_embs = torch.stack([b["question_emb"] for b in batch], dim=0)  # [B, D]

    num_paths = torch.tensor([b["paths_rel_ids"].size(0) for b in batch], dtype=torch.long)
    Pmax = int(num_paths.max().item()) 
    L = batch[0]["paths_rel_ids"].size(1)   # max_path_length

    paths_rel_ids = torch.zeros(B, Pmax, L, dtype=torch.long)
    paths_step_masks = torch.zeros(B, Pmax, L, dtype=torch.bool)

    for i, b in enumerate(batch):
        Pi = b["paths_rel_ids"].size(0)

        paths_rel_ids[i, :Pi] = b["paths_rel_ids"]
        paths_step_masks[i, :Pi] = b["paths_step_masks"].bool()

    pos_batch_ids = []
    pos_path_indices = []
    pos_path_bag_ids = []

    for i, b in enumerate(batch):
        m = int(b["pos_path_indices"].numel())
        if m > 0:
            pos_batch_ids.append(torch.full((m,), i, dtype=torch.long))
            pos_path_indices.append(b["pos_path_indices"].long())
            pos_path_bag_ids.append(b["pos_path_bag_ids"].long())

    if len(pos_batch_ids) == 0:
        pos_batch_ids = torch.empty(0, dtype=torch.long)
        pos_path_indices = torch.empty(0, dtype=torch.long)
        pos_path_bag_ids = torch.empty(0, dtype=torch.long)
    else:
        pos_batch_ids = torch.cat(pos_batch_ids, dim=0)
        pos_path_indices = torch.cat(pos_path_indices, dim=0)
        pos_path_bag_ids = torch.cat(pos_path_bag_ids, dim=0)

    num_bags = torch.tensor([int(b["num_bags"]) for b in batch], dtype=torch.long)

    return {
        "ids": qids,
        "question_embs": q_embs,                 # [B, D]
        "paths_rel_ids": paths_rel_ids,                 # [B, Pmax, L] 
        "paths_step_masks": paths_step_masks,   # [B, Pmax, L]
        "num_paths": num_paths,                 # [B]
        "pos_batch_ids": pos_batch_ids,         # [M]
        "pos_path_indices": pos_path_indices,   # [M]
        "pos_path_bag_ids": pos_path_bag_ids,   # [M]
        "num_bags": num_bags,                   # [B]
    }