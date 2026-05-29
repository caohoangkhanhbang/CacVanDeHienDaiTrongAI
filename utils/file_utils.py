import json
from datasets import load_dataset, Dataset
import os

def get_dataset_name_from_path(path):
    if 'cwq' in path:
        return 'cwq'
    elif 'webqsp' in path:
        return 'webqsp'
    elif 'metaqa-1-hop' in path:
        return 'metaqa-1-hop'
    elif 'metaqa-2-hop' in path:
        return 'metaqa-2-hop'
    elif 'metaqa-3-hop' in path:
        return 'metaqa-3-hop'
    else:
        raise ValueError(f"Unknown dataset in path: {path}")
    
def get_split_from_path(path):
    if 'train' in path:
        return 'train'
    elif 'dev' in path:
        return 'dev'
    elif 'test' in path:
        return 'test'
    else:
        raise ValueError(f"Unknown split in path: {path}")


def get_metaqa_hop(dataset_name):

    hop = int(dataset_name.split('-')[1])

    return hop

def load_metaqa_processed_data(dataset_name, split):

    hop = get_metaqa_hop(dataset_name)
    return load_jsonl(f"data/datasets/processed_metaqa/{hop}-hop/{split}.jsonl")

def load_hf_dataset(dataset_name, split) -> Dataset:

    if dataset_name == 'cwq':
        input_file = os.path.join('rmanluo', 'RoG-cwq')
    else:    
        input_file = os.path.join('rmanluo', 'RoG-webqsp')
    
    if split == 'dev':
        split = 'validation'

    dataset = load_dataset(input_file, split=split)

    return dataset

def load_all_relations(dataset_name):

    if dataset_name == 'cwq' or dataset_name == 'webqsp':
        relation_list = load_json('data/freebase/freebase_relations_filtered.json')
    elif 'metaqa' in dataset_name:
        relation_list = load_lines('data/datasets/processed_metaqa/kb_relations.txt')
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    return relation_list
        

def load_json(filename):
    with open(filename, 'r') as f:
        data = json.load(f)
    return data

def load_jsonl(filename):
    data = []
    with open(filename, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    return data

def load_jsonl_as_dict(filename, key_field):
    data_dict = {}
    with open(filename, 'r') as f:
        for line in f:
            item = json.loads(line)
            key = item[key_field]
            data_dict[key] = item
    return data_dict

def save_json(data, filename, indent=4):
    with open(filename, 'w') as f:
        json.dump(data, f, indent=indent)

def save_jsonl(data_list, filename):
    with open(filename, 'w') as f:
        for item in data_list:
            f.write(json.dumps(item) + "\n")

def load_lines(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f]
    return lines