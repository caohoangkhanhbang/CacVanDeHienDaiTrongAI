import argparse
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from model.text_encoder import GTELargeEN
from tqdm import tqdm
import time
from utils.file_utils import load_all_relations, load_hf_dataset, get_metaqa_hop, load_metaqa_processed_data


def get_q_emb_filename(dataset_name, split, text_encoder_name):

    if dataset_name in ['webqsp', 'cwq']:
        output_dir = f'data/emb/{text_encoder_name}/{dataset_name}'
    elif dataset_name in ['metaqa-1-hop', 'metaqa-2-hop', 'metaqa-3-hop']:
        hop = get_metaqa_hop(dataset_name)
        output_dir = f'data/emb/{text_encoder_name}/metaqa/{hop}-hop'
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    
    output_filename = os.path.join(output_dir, f'{split}_question_emb_dict.pt')

    return output_filename

def get_r_emb_filename(dataset_name, text_encoder_name):
    
    if dataset_name in ['webqsp', 'cwq']:
        output_dir = f'data/emb/{text_encoder_name}'
        output_filename = os.path.join(output_dir, f'freebase_relation_emb_dict.pt')

    elif 'metaqa' in dataset_name:
        output_dir = f'data/emb/{text_encoder_name}/metaqa'
        output_filename = os.path.join(output_dir, f'all_relation_emb_dict.pt')
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    
    return output_filename



def emb_question(dataset_name, split, text_encoder_name):

    output_filename = get_q_emb_filename(dataset_name, split, text_encoder_name)
    output_dir = os.path.dirname(output_filename)

    if os.path.exists(output_filename):
        print(f'Skipping question embedding computation for {dataset_name} split {split} since {output_filename} already exists in {output_filename}.')
        return

    print(f"Starting computation of question embeddings for {dataset_name} split {split} using {text_encoder_name}...")
    start_time = time.time()

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    if dataset_name in ['webqsp', 'cwq']:
        dataset = load_hf_dataset(dataset_name, split)
    elif dataset_name in ['metaqa-1-hop', 'metaqa-2-hop', 'metaqa-3-hop']:
        dataset = load_metaqa_processed_data(dataset_name, split)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    qids = []
    questions = []
    for data in dataset:
        qids.append(data['id'])
        questions.append(data['question'])

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    
    if text_encoder_name == 'gte-large-en-v1.5':
        text_encoder = GTELargeEN(device)

    batch_size = 32
    all_embs = []

    print(f"Processing {len(questions)} questions with batch_size={batch_size}...")

    for i in tqdm(range(0, len(questions), batch_size)):
        batch_questions = questions[i:i+batch_size]
        batch_embs = text_encoder.embed(batch_questions)
        all_embs.append(batch_embs)

    all_embs = torch.cat(all_embs, dim=0)
    question_emb_dict = {qid: emb for qid, emb in zip(qids, all_embs)}

    torch.save(question_emb_dict, output_filename)
    print(f'Saved question embeddings to {output_filename}')
    print(f"Finished computing question embeddings for {dataset_name} split {split} in {time.time() - start_time:.2f} seconds.")


def emb_relation(dataset_name, text_encoder_name):

    output_filename = get_r_emb_filename(dataset_name, text_encoder_name)
    output_dir = os.path.dirname(output_filename)

    if os.path.exists(output_filename):
        print(f'Skipping relation embedding computation for {dataset_name} since {output_filename} already exists in {output_filename}.')
        return

    print(f"Starting computation of relation embeddings for {dataset_name} using {text_encoder_name}...")
    start_time = time.time()

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    all_relations = load_all_relations(dataset_name)

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    
    if text_encoder_name == 'gte-large-en-v1.5':
        text_encoder = GTELargeEN(device)

    batch_size = 32
    all_embs = []
    for i in tqdm(range(0, len(all_relations), batch_size)):
        batch_relations = all_relations[i:i+batch_size]
        batch_embs = text_encoder.embed(batch_relations)
        all_embs.append(batch_embs)

    all_embs = torch.cat(all_embs, dim=0)
    relation_emb_dict = {rel: emb for rel, emb in zip(all_relations, all_embs)}

    torch.save(relation_emb_dict, output_filename)
    print(f'Saved relation embeddings to {output_filename}')
    print(f"Finished computing relation embeddings for {dataset_name} in {time.time() - start_time:.2f} seconds.")



def get_question_emb_dict(dataset_name, text_encoder_name, split):

    emb_filename = get_q_emb_filename(dataset_name, split, text_encoder_name)

    if os.path.exists(emb_filename):
        print(f'Loading question embedding dict from {emb_filename}')
        question_emb_dict = torch.load(emb_filename)
        return question_emb_dict
    else:
        raise ValueError(f"Question embedding file {emb_filename} does not exist. Please run emb.py first to compute and save the question embeddings.")

def get_relation_emb_dict(dataset_name, text_encoder_name):
    
    emb_filename = get_r_emb_filename(dataset_name, text_encoder_name)

    if os.path.exists(emb_filename):
        print(f'Loading relation embedding dict from {emb_filename}')
        relation_emb_dict = torch.load(emb_filename)
        return relation_emb_dict
    else:
        raise ValueError(f"Relation embedding file {emb_filename} does not exist. Please run emb.py first to compute and save the relation embeddings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", "-d", type=str, required=True, choices=['webqsp', 'cwq', 'metaqa-1-hop', 'metaqa-2-hop', 'metaqa-3-hop'], help="Dataset name")
    #parser.add_argument("--split", "-s", type=str, required=True)
    parser.add_argument("--text_encoder", "-t", type=str, default="gte-large-en-v1.5", help="Text encoder model name")
    args = parser.parse_args()

    for split in ['train', 'dev','test']:
        emb_question(args.dataset, split, args.text_encoder)

    emb_relation(args.dataset, args.text_encoder)