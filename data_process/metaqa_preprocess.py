from tqdm import tqdm 
import json
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.file_utils import load_lines, save_jsonl
import re

q_entity_pattern = re.compile(r'\[(.*?)\]')

def preprocess_metaqa_data(hop_dir, split, all_entities):

    output_dir = f"data/datasets/processed_metaqa/{hop_dir}"

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    output_filename = os.path.join(output_dir, f"{split}.jsonl")

    if os.path.exists(output_filename):
        print(f"Processed data already exists at {output_filename}, skipping preprocessing.")
        return

    print(f"Processing MetaQA {hop_dir} {split}...")

    data_list = load_lines(f"data/datasets/metaqa/{hop_dir}/qa_{split}.txt")
    processed_data_list = []

    for i, data in tqdm(enumerate(data_list), desc=f"Processing {hop_dir} {split}", total=len(data_list)):
        
        qid = f"{hop_dir}_{split}_{i}"
        question, answers = data.split("\t")
        q_entity_list = q_entity_pattern.findall(question)

        processed_question = question.replace('[', '').replace(']', '')
        a_entity_list = answers.split("|")

        for q_entity in q_entity_list:
            if q_entity not in all_entities:
                print(f"Warning: Question {question} contains entity {q_entity} not in KB entities.")

        for a_entity in a_entity_list:
            if a_entity not in all_entities:
                print(f"Warning: Question {question} contains answer entity {a_entity} not in KB entities.")

        processed_data_list.append({
            'id': qid,
            'question': processed_question,
            'q_entity': q_entity_list,
            'a_entity': a_entity_list
        })

    save_jsonl(processed_data_list, output_filename)
    print(f"Saved processed data to {output_filename}")
    return
    


def preprocess_metaqa_kb():

    output_dir = "data/datasets/processed_metaqa"

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    lines = load_lines("data/datasets/metaqa/kb.txt") 

    all_entities = set()
    all_relations = set()
    for line in tqdm(lines, desc="Processing MetaQA KB..."):

        s, r, o = line.strip().split('|')
        all_entities.add(s)
        all_entities.add(o)
        all_relations.add(r)
        all_relations.add(r + "_reverse")  # add reverse relation for undirected graph

    all_entities = sorted(all_entities)
    all_relations = sorted(all_relations)

    with open(os.path.join(output_dir, "kb_entities.txt"), "w") as f:
        for entity in all_entities:
            f.write(entity + "\n")

    with open(os.path.join(output_dir, "kb_relations.txt"), "w") as f:
        for relation in all_relations:
            f.write(relation + "\n")

    return all_entities, all_relations
    


if __name__ == "__main__":
    

    all_entities, all_relations = preprocess_metaqa_kb()

    for hop_dir in ['1-hop', '2-hop', '3-hop']:
        for split in ['train', 'dev', 'test']:
            preprocess_metaqa_data(hop_dir, split, all_entities)   