import argparse
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from multiprocessing import Pool, Manager 
from tqdm import tqdm

from utils.graph_utils import build_graph, bfs_all_paths
from utils.file_utils import load_all_relations, load_hf_dataset
from emb import get_question_emb_dict, get_relation_emb_dict
import json
import time
from collections import defaultdict
import random
random.seed(42)

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)

MAX_HOP_WEBQSP = 2
MAX_HOP_CWQ = 3

MAX_NUM_PATHS_PER_SAMPLE = 1000

MAX_NUM_EXT_PATHS_PER_SAMPLE = 400
MAX_NUM_DEV_PATHS_PER_SAMPLE = 300

worker_max_hop = None
worker_all_relations = None
worker_q_emb_dict = None
worker_r_emb_dict = None
worker_undirected = None

def init_worker(max_hop, all_relations, q_emb_dict, r_emb_dict, undirected):

    global worker_max_hop, worker_all_relations, worker_q_emb_dict, worker_r_emb_dict, worker_undirected
    worker_max_hop = max_hop
    worker_all_relations = all_relations
    worker_q_emb_dict = q_emb_dict
    worker_r_emb_dict = r_emb_dict
    worker_undirected = undirected

def worker_run(sample):

    global worker_max_hop, worker_all_relations, worker_q_emb_dict, worker_r_emb_dict, worker_undirected

    #try:
    id = sample['id']
    question = sample['question']
    triple_list = sample['graph']

    graph, all_entities_set, all_relations_set = build_graph(
        triples=triple_list,
        directed=not worker_undirected,
        relation_filter=worker_all_relations
    )

    relation2id = {r: i for i, r in enumerate(worker_all_relations)}

    q_entity_list = sample['q_entity']
    a_entity_list = sample['a_entity']
    a_entity_list = sorted([ent for ent in a_entity_list if ent in all_entities_set])
    
    q_emb = worker_q_emb_dict[id]                     
    r_embs = torch.stack([worker_r_emb_dict[r] for r in worker_all_relations], dim=0)  # (R, d)
    rel_scores = r_embs @ q_emb   

    path_data = []
    for q_entity in q_entity_list:

        if q_entity not in all_entities_set:
            print(f"Warning: q_entity {q_entity} not in graph.")
            continue

        all_paths, all_end_entities, pos_path_indices = bfs_all_paths(
            graph,
            start_node=q_entity,
            max_hop=worker_max_hop,
            target_nodes=a_entity_list,
            visit_once=True
        )

        # Negative sampling 
        all_pos_path_infos, truncated_neg_paths, extended_neg_paths, \
            deviated_neg_paths, other_neg_paths = path_process_with_negative_sampling(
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
            "neg_paths": {
                "truncated_neg_paths": truncated_neg_paths,
                "extended_neg_paths": extended_neg_paths,
                "deviated_neg_paths": deviated_neg_paths,
                "other_neg_paths": other_neg_paths,
            },                
        })
    
    result_obj = {
        "id": id,
        "question": question,
        "a_entity_list": a_entity_list,
        "path_data": path_data,
    }

    return result_obj

    # except Exception as e:
    #     print(f"Error processing sample id: {sample['id']}\nException: {e}")
    #     return None
    

def path_process_with_negative_sampling(all_paths, all_end_entities, pos_path_indices, a_entity_list, rel_scores, relation2id):

    a_entity2id = {ent: idx for idx, ent in enumerate(a_entity_list)}

    truncated_neg_paths = set()
    extended_neg_paths = set()
    deviated_neg_paths = set()
    other_neg_paths = set()

    path_score_dict = dict()
    pos_paths = set()

    truncated_to_pos_map = {}
    pos_to_extended_candidates = defaultdict(list)
    pos_to_deviated_candidates = defaultdict(list)
    pos_rel_ids = set()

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

        pos_path_tuple = tuple(path_rel_ids)
        pos_paths.add(pos_path_tuple)
        pos_rel_ids.update(path_rel_ids)

        all_pos_path_infos.append({
            "path": path_rel_ids,
            "hit_a_entity_id_list": [a_entity2id[ent] for ent in hit_answers],
            "recall": recall,
            "precise": precise,
            "f1": f1,
            "sim_score": rel_scores[path_rel_ids].mean().item()
        })

        # truncate path for negative sampling
        idx = len(pos_path) - 1
        while idx > 0:
            truncated_path_tuple = pos_path_tuple[:idx]
            truncated_neg_paths.add(truncated_path_tuple)
            truncated_to_pos_map[truncated_path_tuple] = pos_path_tuple
            idx -= 1


    for i, (path, end_entities) in enumerate(zip(all_paths, all_end_entities)):

        path_tuple = tuple([relation2id[rel] for rel in path])
        path_score_dict[path_tuple] = rel_scores[list(path_tuple)].mean().item()

        if i in pos_path_indices or len(path) == 0:
            continue  # skip positive paths and zero-length paths
        
        # extend positive paths for negative sampling
        parent_path_tuple = path_tuple[:-1]
        if parent_path_tuple in pos_paths:
            pos_to_extended_candidates[parent_path_tuple].append(path_tuple)
            continue
        
        # deviate positive paths for negative sampling
        if len(path) > 1 and parent_path_tuple in truncated_neg_paths:
            pos_to_deviated_candidates[truncated_to_pos_map[parent_path_tuple]].append(path_tuple)
            continue

        other_neg_paths.add(path_tuple)

    # filter extended and deviated candidates by relation overlap and path similarity
    
    for pos_path in pos_paths:

        num_ext_candidates_per_pos_path = max(1, int(MAX_NUM_EXT_PATHS_PER_SAMPLE / len(pos_paths)))
        ext_cand_paths = pos_to_extended_candidates[pos_path]
        ext_cand_paths = sorted(ext_cand_paths, key=lambda x: path_score_dict[x], reverse=True)[:int(num_ext_candidates_per_pos_path)]
        extended_neg_paths.update(ext_cand_paths)

        num_dev_candidates_per_pos_path = max(1, int(MAX_NUM_DEV_PATHS_PER_SAMPLE / len(pos_paths)))
        dev_cand_paths = pos_to_deviated_candidates[pos_path]
        dev_cand_paths = sorted(dev_cand_paths, key=lambda x: path_score_dict[x], reverse=True)[:int(num_dev_candidates_per_pos_path)]
        deviated_neg_paths.update(dev_cand_paths)

    # rank other negative paths by relation overlap and path similarity
    other_neg_list = list(other_neg_paths)
    overlap_sorted_other_neg_list = sorted(
        other_neg_list, 
        key=lambda x: (overlap_rel_num(x, pos_rel_ids), path_score_dict.get(x, 0.0)), 
        reverse=True
    )

    score_sorted_other_neg_list = sorted(
        other_neg_list,
        key=lambda x: path_score_dict[x],
        reverse=True
    )

    top_ranked_other_neg_paths = set(overlap_sorted_other_neg_list[:50]) | set(score_sorted_other_neg_list[:50]) 

    current_num_neg_paths = len(extended_neg_paths) + len(deviated_neg_paths) + len(top_ranked_other_neg_paths)
    # num_random_paths = min(MAX_NUM_PATHS_PER_SAMPLE - current_num_neg_paths - len(all_pos_path_infos), 
    #                        MAX_NUM_NEG_PATHS_PER_SAMPLE - current_num_neg_paths)
    num_random_paths = MAX_NUM_PATHS_PER_SAMPLE - current_num_neg_paths - len(all_pos_path_infos)
    
    if num_random_paths > 0:
        remaining_neg_paths = list(other_neg_paths - top_ranked_other_neg_paths)
        random_neg_paths = set(random.sample(remaining_neg_paths, min(num_random_paths, len(remaining_neg_paths))))

    else:
        random_neg_paths = set()
        
    all_other_neg_paths = top_ranked_other_neg_paths | random_neg_paths
    

    return all_pos_path_infos,  list(truncated_neg_paths), list(extended_neg_paths), list(deviated_neg_paths), list(all_other_neg_paths)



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
    dataset = load_hf_dataset(args.dataset, args.split) 
    output_dir = f"data/mil_path_data/{args.dataset}"
    #output_file = os.path.join(output_dir, f"{args.split}.pkl.gz")
    output_file = os.path.join(output_dir, f"{args.split}_ns.jsonl")

    if args.undirected:
        output_file = output_file.replace(".jsonl", "_undirected.jsonl")

    if os.path.exists(output_file):
        print(f"Output file {output_file} already exists. Skipping processing.")
        return

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    if args.dataset == "webqsp":
        max_hop = MAX_HOP_WEBQSP
    else:
        max_hop = MAX_HOP_CWQ        
            
    print(f"Processing {args.dataset} {args.split} with {args.num_workers} processes...")

    all_relations = load_all_relations(args.dataset)
    question_emb_dict = get_question_emb_dict(args.dataset, text_encoder_name='gte-large-en-v1.5', split=args.split)
    relation_emb_dict = get_relation_emb_dict(args.dataset, text_encoder_name='gte-large-en-v1.5')
    
    num_pos_path_list = []
    num_truncated_neg_path_list = []
    num_extended_neg_path_list = []
    num_deviated_neg_path_list = []
    num_other_neg_path_list = []
    num_all_neg_path_list = []

    with open (output_file, "a", encoding="utf-8") as f:
        with Pool(processes=args.num_workers, initializer=init_worker, initargs=(max_hop, all_relations, question_emb_dict, relation_emb_dict, args.undirected)) as pool:
            
            results_iterator = pool.imap(worker_run, dataset, chunksize=1)
            
            for result in tqdm(results_iterator, total=len(dataset), desc="Processing"):
                for path_data in result["path_data"]:
                    num_pos_path_list.append(len(path_data["pos_path_infos"]))
                    num_truncated_neg_path_list.append(len(path_data["neg_paths"]["truncated_neg_paths"]))
                    num_extended_neg_path_list.append(len(path_data["neg_paths"]["extended_neg_paths"]))
                    num_deviated_neg_path_list.append(len(path_data["neg_paths"]["deviated_neg_paths"]))
                    num_other_neg_path_list.append(len(path_data["neg_paths"]["other_neg_paths"]))
                    num_all_neg_path_list.append(
                        len(path_data["neg_paths"]["truncated_neg_paths"]) +
                        len(path_data["neg_paths"]["extended_neg_paths"]) +
                        len(path_data["neg_paths"]["deviated_neg_paths"]) +
                        len(path_data["neg_paths"]["other_neg_paths"])
                    )
                    path_data["neg_paths"] = path_data["neg_paths"]["truncated_neg_paths"] + \
                                              path_data["neg_paths"]["extended_neg_paths"] + \
                                              path_data["neg_paths"]["deviated_neg_paths"] + \
                                              path_data["neg_paths"]["other_neg_paths"]
                if result is not None:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
                    f.flush()
    
    total_time = time.time() - start_time
    print(f"Total processing time (seconds): {total_time:.2f}")
    print(f"Number of samples processed: {len(dataset)}")
    print(f"Number of positive paths per sample: avg={sum(num_pos_path_list)/len(num_pos_path_list):.2f}, max={max(num_pos_path_list)}, min={min(num_pos_path_list)}")
    print(f"Number of truncated negative paths per sample: avg={sum(num_truncated_neg_path_list)/len(num_truncated_neg_path_list):.2f}, max={max(num_truncated_neg_path_list)}, min={min(num_truncated_neg_path_list)}")
    print(f"Number of extended negative paths per sample: avg={sum(num_extended_neg_path_list)/len(num_extended_neg_path_list):.2f}, max={max(num_extended_neg_path_list)}, min={min(num_extended_neg_path_list)}")
    print(f"Number of deviated negative paths per sample: avg={sum(num_deviated_neg_path_list)/len(num_deviated_neg_path_list):.2f}, max={max(num_deviated_neg_path_list)}, min={min(num_deviated_neg_path_list)}")
    print(f"Number of other negative paths per sample: avg={sum(num_other_neg_path_list)/len(num_other_neg_path_list):.2f}, max={max(num_other_neg_path_list)}, min={min(num_other_neg_path_list)}")
    print(f"Number of all negative paths per sample: avg={sum(num_all_neg_path_list)/len(num_all_neg_path_list):.2f}, max={max(num_all_neg_path_list)}, min={min(num_all_neg_path_list)}")
    print(f"Finished processing. Output saved to {output_file}.")

    stats_output_file = output_file.replace(".jsonl", "_stats.txt")
    with open(stats_output_file, "w", encoding="utf-8") as stats_f:
        stats_f.write(f"Total processing time (seconds): {total_time:.2f}\n")
        stats_f.write(f"Number of samples processed: {len(dataset)}\n")
        stats_f.write(f"Number of positive paths per sample: avg={sum(num_pos_path_list)/len(num_pos_path_list):.2f}, max={max(num_pos_path_list)}, min={min(num_pos_path_list)}\n")
        stats_f.write(f"Number of truncated negative paths per sample: avg={sum(num_truncated_neg_path_list)/len(num_truncated_neg_path_list):.2f}, max={max(num_truncated_neg_path_list)}, min={min(num_truncated_neg_path_list)}\n")
        stats_f.write(f"Number of extended negative paths per sample: avg={sum(num_extended_neg_path_list)/len(num_extended_neg_path_list):.2f}, max={max(num_extended_neg_path_list)}, min={min(num_extended_neg_path_list)}\n")
        stats_f.write(f"Number of deviated negative paths per sample: avg={sum(num_deviated_neg_path_list)/len(num_deviated_neg_path_list):.2f}, max={max(num_deviated_neg_path_list)}, min={min(num_deviated_neg_path_list)}\n")
        stats_f.write(f"Number of other negative paths per sample: avg={sum(num_other_neg_path_list)/len(num_other_neg_path_list):.2f}, max={max(num_other_neg_path_list)}, min={min(num_other_neg_path_list)}\n")
        stats_f.write(f"Number of all negative paths per sample: avg={sum(num_all_neg_path_list)/len(num_all_neg_path_list):.2f}, max={max(num_all_neg_path_list)}, min={min(num_all_neg_path_list)}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", "-d", required=True, choices=["webqsp", "cwq"])
    parser.add_argument("--split", "-s", default="train")
    parser.add_argument("--num_workers", "-n", type=int, default=8)
    parser.add_argument("--undirected", action="store_true")
    args = parser.parse_args()

    main(args)
