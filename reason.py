import argparse
import json
import os
import re
import sys
from collections import defaultdict
from functools import partial
from multiprocessing import Pool
from typing import Any, Dict, List, Optional, Set, Tuple

from openai import OpenAI
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), ".")))

from utils.file_utils import (
    get_dataset_name_from_path,
    load_all_relations,
    load_hf_dataset,
    load_jsonl,
    load_lines,
    load_metaqa_processed_data,
    save_jsonl,
)
from utils.graph_utils import bfs_with_rule, build_graph
from utils.prompts import (
    PATH_END_TOKEN,
    PATH_SEP_TOKEN,
    PATH_START_TOKEN,
    REL_SEP_TOKEN,
    qa_path_sys_prompt,
    qa_user_prompt_template,
)
from utils.qa_utils import eval_all_metrics


_client: Optional[OpenAI] = None
_client_cfg: Optional[Tuple[str, str]] = None


def _get_env_api_key() -> str:
    return (
        os.getenv("OPENAI_API_KEY")
        or os.getenv("OPENAI_APIKEY")
        or os.getenv("OPENAI_KEY")
        or ""
    )


def _get_env_base_url() -> str:
    return os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE") or ""


def _ensure_client(api_key: str, base_url: str) -> OpenAI:
    global _client, _client_cfg
    if not api_key:
        api_key = _get_env_api_key()
    if not base_url:
        base_url = _get_env_base_url() or "XXXX"
    cfg = (api_key or "", base_url or "")
    if _client is None or _client_cfg != cfg:
        _client = OpenAI(api_key=api_key, base_url=base_url)
        _client_cfg = cfg
    return _client


def _ensure_question_mark(question: Optional[str]) -> str:
    if question is None:
        return ""
    q = str(question).strip()
    if not q:
        return ""
    return q if q.endswith("?") else q + "?"


def _get_answer_list(sample: Dict[str, Any]) -> List[str]:
    ans = sample.get("a_entity")
    if ans is None:
        ans = sample.get("answer")
    if ans is None:
        return []
    if isinstance(ans, list):
        return [str(a) for a in ans]
    return [str(ans)]


def _clean_relation_token(tok: str) -> str:
    tok = str(tok).strip()
    tok = tok.strip("`\"' \t\r\n")
    tok = tok.replace("\u2192", "->")
    if tok.startswith("~"):
        tok = tok[1:].strip()
    return tok.lower().strip()


_NUM_PREFIX_RE = re.compile(r"^\s*\d+[\.)\-]\s*")
_REL_SPLIT_RE = re.compile(r"\s*->\s*")


def _split_relations(path_str: str) -> List[str]:
    s = str(path_str).strip()
    s = s.replace("\n", " ").replace("\t", " ")
    s = re.sub(r"\s+", " ", s).strip()
    s = s.strip(" ,;")
    if not s:
        return []

    if REL_SEP_TOKEN and REL_SEP_TOKEN in s:
        rels = [t for t in s.split(REL_SEP_TOKEN) if t.strip()]
    elif "->" in s:
        rels = [t for t in _REL_SPLIT_RE.split(s) if t.strip()]
    else:
        rels = [s]

    rels = [_clean_relation_token(t) for t in rels]
    rels = [t for t in rels if t]
    return rels


def extract_relation_paths_from_text(text: Any) -> List[List[str]]:
    if text is None:
        return []
    s = str(text).strip()

    segments = re.findall(
        re.escape(PATH_START_TOKEN) + r"(.*?)" + re.escape(PATH_END_TOKEN), s, flags=re.DOTALL
    )

    if not segments:
        # No PATH tokens: fall back to newline-separated paths.
        lines = [_NUM_PREFIX_RE.sub("", ln.strip()) for ln in s.split("\n") if ln.strip()]
        segments = lines if lines else [s]

    rel_paths: List[List[str]] = []
    for seg in segments:
        seg = str(seg).strip()
        blobs = [p.strip() for p in seg.split(PATH_SEP_TOKEN)] if PATH_SEP_TOKEN in seg else [seg]
        for blob in blobs:
            rels = _split_relations(blob)
            if rels:
                rel_paths.append(rels)

    seen: Set[Tuple[str, ...]] = set()
    uniq: List[List[str]] = []
    for p in rel_paths:
        key = tuple(p)
        if key not in seen:
            uniq.append(p)
            seen.add(key)
    return uniq


def filter_rel_paths(rel_paths: List[List[str]], allowed_relations: Set[str]) -> List[List[str]]:
    filtered: List[List[str]] = []
    seen: Set[Tuple[str, ...]] = set()
    for path in rel_paths:
        norm = [_clean_relation_token(r) for r in path]
        if not norm:
            continue
        if not all(r in allowed_relations for r in norm):
            continue
        key = tuple(norm)
        if key in seen:
            continue
        seen.add(key)
        filtered.append(norm)
    return filtered


def _load_metaqa_graph(undirected: bool, relation_filter: Set[str]):
    # MetaQA KB
    kb_path = "data/datasets/metaqa/kb.txt"
    triples = [ln.split("|") for ln in load_lines(kb_path)]
    graph, _, _ = build_graph(
        triples=triples,
        directed=not undirected,
        add_reverse=True,
        relation_filter=relation_filter,
    )
    return graph


def ground_beam_search_predictions(
    gen_path_file: str,
    dataset_name: str,
    split: str,
    undirected: bool,
) -> List[Dict[str, Any]]:
    gen_path_data = load_jsonl(gen_path_file)

    gen_path_pred_dict: Dict[str, Dict[str, List[Any]]] = defaultdict(lambda: defaultdict(list))
    for row in gen_path_data:
        qid = row.get("id")
        start_entity = row.get("start_entity")
        preds = row.get("predictions") or []
        if qid is None or start_entity is None:
            continue
        if isinstance(preds, list):
            gen_path_pred_dict[str(qid)][str(start_entity)] = preds
        else:
            gen_path_pred_dict[str(qid)][str(start_entity)] = [preds]

    all_relations = load_all_relations(dataset_name)
    allowed_relations = set([str(r).strip().lower() for r in all_relations])

    if dataset_name in ["cwq", "webqsp"]:
        dataset_iter = load_hf_dataset(dataset_name, split=split)
        metaqa_graph = None
    else:
        dataset_iter = load_metaqa_processed_data(dataset_name, split=split)
        metaqa_graph = _load_metaqa_graph(undirected=undirected, relation_filter=allowed_relations)

    grounded_samples: List[Dict[str, Any]] = []
    for sample in tqdm(dataset_iter, desc="Grounding"):
        qid = str(sample.get("id"))
        question = _ensure_question_mark(sample.get("question"))
        start_entity_list = sample.get("q_entity") or []
        if not isinstance(start_entity_list, list):
            start_entity_list = [start_entity_list]
        answer = _get_answer_list(sample)

        if metaqa_graph is not None:
            graph = metaqa_graph
        else:
            triple_list = sample.get("graph") or []
            graph, _, _ = build_graph(
                triples=triple_list,
                directed=not undirected,
                add_reverse=False,
                relation_filter=set(all_relations),
            )

        grounded_gen_paths: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        all_end_entities: Set[str] = set()

        for start_entity in start_entity_list:
            start_entity = str(start_entity)
            preds = gen_path_pred_dict.get(qid, {}).get(start_entity, [])

            parsed_rel_paths: List[List[str]] = []
            for pred in preds:
                parsed_rel_paths.extend(extract_relation_paths_from_text(pred))
            parsed_rel_paths = filter_rel_paths(parsed_rel_paths, allowed_relations)

            for rel_path in parsed_rel_paths:
                path_instances = bfs_with_rule(graph, start_entity, rel_path, visit_once=True)
                end_entities: Set[str] = set()
                for p in path_instances:
                    if p:
                        end_entities.add(str(p[-1][2]))
                if end_entities:
                    end_entities_list = sorted(end_entities)
                    grounded_gen_paths[start_entity].append(
                        {"rel_path": rel_path, "end_entities": end_entities_list}
                    )
                    all_end_entities.update(end_entities_list)

        metrics = eval_all_metrics(list(all_end_entities), answer, question)
        grounded_samples.append(
            {
                "id": qid,
                "question": question,
                "answer": answer,
                "grounded_gen_path_dict": dict(grounded_gen_paths),
                "answer_recall": metrics["recall"],
                "answer_hit": metrics["hit"],
                "num_grounded_paths": sum(len(v) for v in grounded_gen_paths.values()),
            }
        )

    return grounded_samples


def get_pred(pred_text: Optional[str]) -> List[str]:
    if pred_text is None:
        return []
    pred_text = str(pred_text).strip()
    prediction = [p.strip() for p in pred_text.split("\n")]
    prediction = [p for p in prediction if p]
    return prediction


def predict(sample: Dict[str, Any], model_name: str, api_key: str, base_url: str) -> Dict[str, Any]:
    client = _ensure_client(api_key=api_key, base_url=base_url)

    qid = sample["id"]
    question = sample["question"]
    answer = sample["answer"]
    grounded_gen_path_dict = sample["grounded_gen_path_dict"]

    res: Dict[str, Any] = {
        "id": qid,
        "question": question,
        "answer": answer,
    }

    input_paths: List[Tuple[str, List[str], List[str]]] = []
    for start_entity in grounded_gen_path_dict:
        items = grounded_gen_path_dict[start_entity]
        for item in items:
            input_paths.append((start_entity, item["rel_path"], item["end_entities"]))

    path_str = ""
    for start_entity, rel_path, end_entities in input_paths:
        path_str += (
            f"Start Entity: {start_entity}, Relation Path: {' -> '.join(rel_path)}, "
            f"End Entities: {'<SEP>'.join(end_entities)}\n"
        )

    user_prompt = qa_user_prompt_template.format(path_str=path_str, question=question)
    system_prompt = qa_path_sys_prompt

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=0.0,
            max_tokens=1024,
        )
        output = response.choices[0].message.content
    except Exception as e:
        print(f"Error during API call for qid {qid}: {e}")
        output = ""

    prediction = get_pred(output)
    res["prediction"] = prediction

    all_metrics = eval_all_metrics(prediction, answer, question)
    res["f1_score"] = all_metrics["f1"]
    res["precision"] = all_metrics["precision"]
    res["recall"] = all_metrics["recall"]
    res["hit@1"] = all_metrics["hit@1"]
    res["hit"] = all_metrics["hit"]

    res["output"] = output
    res["grounded_gen_paths"] = input_paths
    res["system_prompt"] = system_prompt
    res["user_prompt"] = user_prompt
    return res


def _write_eval_summary(output_filename: str, rows: List[Dict[str, Any]]):
    if not rows:
        return
    f1 = sum(r.get("f1_score", 0.0) for r in rows) / len(rows)
    precision = sum(r.get("precision", 0.0) for r in rows) / len(rows)
    recall = sum(r.get("recall", 0.0) for r in rows) / len(rows)
    hitat1 = sum(r.get("hit@1", 0.0) for r in rows) / len(rows)
    hit = sum(r.get("hit", 0.0) for r in rows) / len(rows)

    summary_path = output_filename.replace(".jsonl", "_eval_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"Average F1 Score: {f1:.4f}\n")
        f.write(f"Average Precision: {precision:.4f}\n")
        f.write(f"Average Recall: {recall:.4f}\n")
        f.write(f"Average Hit@1: {hitat1:.4f}\n")
        f.write(f"Average Hit: {hit:.4f}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Ground beam_search path predictions and run QA inference (OpenAI)."
    )
    parser.add_argument(
        "--gen_path_file",
        required=True,
        type=str,
        help="beam_search output jsonl (must contain id/start_entity/predictions)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=["cwq", "webqsp", "metaqa-1-hop", "metaqa-2-hop", "metaqa-3-hop"],
        help="dataset name (if not set, inferred from gen_path_file path)",
    )
    parser.add_argument("--undirected", action="store_true", help="use undirected graph")
    parser.add_argument(
        "--grounded_file",
        type=str,
        default=None,
        help="optional path to save grounded jsonl (default: gen_path_file with _grounded suffix)",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="path to save QA inference results (default: gen_path_file with _reason suffix)",
    )
    parser.add_argument("--model_name", type=str, default="gpt-4o-mini")
    parser.add_argument(
        "--api_key",
        type=str,
        default="",
        help="OpenAI API key (optional; if empty, read from env OPENAI_API_KEY)",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default="",
        help="OpenAI base url (optional; if empty, read from env OPENAI_BASE_URL; else default XXXX)",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=1,
        help="number of processes for OpenAI calls (1 recommended unless you know rate limits)",
    )
    args = parser.parse_args()

    dataset_name = args.dataset
    if dataset_name is None:
        dataset_name = get_dataset_name_from_path(args.gen_path_file)

    grounded_file = args.grounded_file
    if grounded_file is None:
        grounded_file = args.gen_path_file.replace(".jsonl", "_grounded.jsonl")

    output_file = args.output_file
    if output_file is None:
        base = args.gen_path_file.replace(".jsonl", "")
        output_file = f"{base}_reason.jsonl"

    # 1) Ground
    if os.path.exists(grounded_file):
        grounded_samples = load_jsonl(grounded_file)
        print(f"Loaded grounded file: {grounded_file} ({len(grounded_samples)} samples)")
    else:
        grounded_samples = ground_beam_search_predictions(
            gen_path_file=args.gen_path_file,
            dataset_name=dataset_name,
            split="test",
            undirected=args.undirected,
        )
        save_jsonl(grounded_samples, grounded_file)
        print(f"Saved grounded file: {grounded_file}")

    # 2) QA inference

    finished_ids: Set[str] = set()
    results: List[Dict[str, Any]] = []
    if os.path.exists(output_file):
        existing = load_jsonl(output_file)
        results.extend(existing)
        finished_ids = set(str(r.get("id")) for r in existing if r.get("id") is not None)
        if finished_ids:
            print(f"Resuming: found {len(finished_ids)} finished ids in {output_file}")

    pending = [s for s in grounded_samples if str(s.get("id")) not in finished_ids]
    if not pending:
        print("No pending samples.")
        _write_eval_summary(output_file, results)
        return

    worker = partial(
        predict,
        model_name=args.model_name,
        api_key=args.api_key,
        base_url=args.base_url,
    )

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    if args.n and args.n > 1:
        with Pool(args.n) as p, open(output_file, "a", encoding="utf-8") as f:
            for res in tqdm(p.imap(worker, pending), total=len(pending), desc="Reasoning"):
                results.append(res)
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
    else:
        with open(output_file, "a", encoding="utf-8") as f:
            for sample in tqdm(pending, total=len(pending), desc="Reasoning"):
                res = worker(sample)
                results.append(res)
                f.write(json.dumps(res, ensure_ascii=False) + "\n")

    print(f"Results saved to {output_file}")
    _write_eval_summary(output_file, results)


if __name__ == "__main__":
    main()
