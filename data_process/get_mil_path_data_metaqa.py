import argparse
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from multiprocessing import Pool
from tqdm import tqdm
from utils.graph_utils import build_graph, bfs_all_paths
from utils.file_utils import load_jsonl, load_all_relations, load_lines
from emb import get_question_emb_dict, get_relation_emb_dict
import json
import time


os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)

worker_max_hop = None
worker_all_relations = None
worker_q_emb_dict = None
worker_r_emb_dict = None
worker_undirected = None
worker_graph = None

def init_worker(max_hop, all_relations, q_emb_dict, r_emb_dict, undirected, graph):

    global worker_max_hop, worker_all_relations, worker_q_emb_dict, worker_r_emb_dict, worker_undirected, worker_graph
    worker_max_hop = max_hop
    worker_all_relations = all_relations
    worker_q_emb_dict = q_emb_dict
    worker_r_emb_dict = r_emb_dict
    worker_undirected = undirected
    worker_graph = graph

def worker_run(sample):

    global worker_max_hop, worker_all_relations, worker_q_emb_dict, worker_r_emb_dict, worker_undirected, worker_graph

    try:
        qid = sample['id']
        question = sample['question']

        relation2id = {r: i for i, r in enumerate(worker_all_relations)}

        q_entity_list = sample['q_entity']
        a_entity_list = sample['a_entity']
        
        q_emb = worker_q_emb_dict[qid]                     
        r_embs = torch.stack([worker_r_emb_dict[r] for r in worker_all_relations], dim=0)  # (R, d)
        rel_scores = r_embs @ q_emb   

        path_data = []
        for q_entity in q_entity_list:

            all_paths, all_end_entities, pos_path_indices = bfs_all_paths(
                worker_graph,
                start_node=q_entity,
                max_hop=worker_max_hop,
                target_nodes=a_entity_list,
                visit_once=True
            )

            # Negative sampling 
            all_pos_path_infos, neg_paths = path_process(
                    all_paths,
                    all_end_entities,
                    pos_path_indices,
                    a_entity_list,
                    rel_scores,
                    relation2id
                )

            path_data.append({
                "q_entity": q_entity,
                "pos_path_infos": all_pos_path_infos,
                "neg_paths": neg_paths  
            })
        
        result_obj = {
            "id": qid,
            "question": question,
            "a_entity_list": a_entity_list,
            "path_data": path_data,
        }

        return result_obj

    except Exception as e:
        print(f"Error processing sample id: {sample['id']}\nException: {e}")
        return None
    

def path_process(all_paths, all_end_entities, pos_path_indices, a_entity_list, rel_scores, relation2id):

    a_entity2id = {ent: idx for idx, ent in enumerate(a_entity_list)}

    all_pos_path_infos = []
    for pos_idx in pos_path_indices:
        pos_path = all_paths[pos_idx]
        if len(pos_path) <= 0:
            continue
        end_entities = all_end_entities[pos_idx]
        hit_answers = set(end_entities) & set(a_entity_list)
        recall = len(hit_answers) / len(a_entity_list) if len(a_entity_list) > 0 else 0.0
        precise = len(hit_answers) / len(end_entities) if len(end_entities) > 0 else 0.0
        f1 = 2 * recall * precise / (recall + precise) if (recall + precise) > 0 else 0.0
        path_rel_ids = [relation2id[rel] for rel in pos_path]

        all_pos_path_infos.append({
            "path": path_rel_ids,
            "hit_a_entity_id_list": [a_entity2id[ent] for ent in hit_answers],
            "recall": recall,
            "precise": precise,
            "f1": f1,
            "sim_score": rel_scores[path_rel_ids].mean().item()
        })

    neg_paths = []
    for i, (path, end_entities) in enumerate(zip(all_paths, all_end_entities)):

        if i in pos_path_indices or len(path) == 0:
            continue  # skip positive paths and zero-length paths

        neg_paths.append([relation2id[rel] for rel in path])
    
    return all_pos_path_infos, neg_paths


def jaccard_similarity(path1, path2):
    set1 = set(path1)
    set2 = set(path2)
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    if union == 0:
        return 0.0
    return intersection / union       

def overlap_rel_num(path, all_pos_rels):
    path_rels = set(path)
    overlap_count = len(path_rels & all_pos_rels)
    return overlap_count
    

def main(args):

    start_time = time.time()

    input_filename = f'data/datasets/processed_metaqa/{args.hop}-hop/{args.split}.jsonl'
    dataset = load_jsonl(input_filename)
    output_dir = f"data/mil_path_data/metaqa-{args.hop}-hop"
    
    output_file = os.path.join(output_dir, f"{args.split}.jsonl")

    if args.undirected:
        output_file = output_file.replace(".jsonl", "_undirected.jsonl")

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    max_hop = args.hop    
            
    print(f"Processing MetaQA hop-{args.hop} {args.split} with {args.num_workers} processes...")

    all_relations = load_all_relations('metaqa')
    question_emb_dict = get_question_emb_dict(f'metaqa_{args.hop}-hop',text_encoder_name='gte-large-en-v1.5', split=args.split)
    relation_emb_dict = get_relation_emb_dict('metaqa' ,text_encoder_name='gte-large-en-v1.5')

    lines = load_lines("data/datasets/metaqa/kb.txt") 
    triple_list = [line.split('|') for line in lines]

    graph, all_entities_in_graph, all_relations_in_graph = build_graph(
        triples=triple_list,
        directed=not args.undirected,
        add_reverse=True,
        relation_filter=all_relations
    )
    
    num_pos_path_list = []
    num_all_neg_path_list = []
    with open (output_file, "a", encoding="utf-8") as f:
        with Pool(processes=args.num_workers, initializer=init_worker, initargs=(max_hop, all_relations, question_emb_dict, relation_emb_dict, args.undirected, graph)) as pool:
            
            results_iterator = pool.imap(worker_run, dataset, chunksize=1)
            
            for result in tqdm(results_iterator, total=len(dataset), desc="Processing"):
                for path_data in result["path_data"]:
                    num_pos_path_list.append(len(path_data["pos_path_infos"]))
                    num_all_neg_path_list.append(len(path_data["neg_paths"]))
                if result is not None:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
                    f.flush()
    
    total_time = time.time() - start_time
    print(f"Number of samples processed: {len(dataset)}")
    print(f"Number of positive paths per sample: avg={sum(num_pos_path_list)/len(num_pos_path_list):.2f}, max={max(num_pos_path_list)}, min={min(num_pos_path_list)}")
    print(f"Number of all negative paths per sample: avg={sum(num_all_neg_path_list)/len(num_all_neg_path_list):.2f}, max={max(num_all_neg_path_list)}, min={min(num_all_neg_path_list)}")
    print(f"Finished processing. Output saved to {output_file}.")

    stats_output_file = output_file.replace(".jsonl", "_stats.txt")
    with open(stats_output_file, "w", encoding="utf-8") as stats_f:
        stats_f.write(f"Total processing time (seconds): {total_time:.2f}\n")
        stats_f.write(f"Number of samples processed: {len(dataset)}\n")
        stats_f.write(f"Number of positive paths per sample: avg={sum(num_pos_path_list)/len(num_pos_path_list):.2f}, max={max(num_pos_path_list)}, min={min(num_pos_path_list)}\n")
        stats_f.write(f"Number of all negative paths per sample: avg={sum(num_all_neg_path_list)/len(num_all_neg_path_list):.2f}, max={max(num_all_neg_path_list)}, min={min(num_all_neg_path_list)}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hop", required=True, type=int, choices=[1, 2, 3])
    parser.add_argument("--split", "-s", default="train")
    parser.add_argument("--num_workers", "-n", type=int, default=8)
    parser.add_argument("--undirected", action="store_true")
    args = parser.parse_args()

    main(args)
