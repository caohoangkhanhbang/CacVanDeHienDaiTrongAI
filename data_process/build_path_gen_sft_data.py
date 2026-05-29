import argparse
import json
import os
import sys
from typing import Optional, Iterator, Any, Dict

from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.file_utils import (
    get_dataset_name_from_path,
    get_metaqa_hop,
    load_hf_dataset,
    load_metaqa_processed_data,
)
from utils.prompts import PATH_END_TOKEN, PATH_START_TOKEN, REL_SEP_TOKEN, path_gen_prompt


def _ensure_question_mark(question: Optional[str]) -> str:
    if question is None:
        return ""
    question = question.strip()
    if not question:
        return ""
    if question.endswith("?"):
        return question
    return question + "?"


def _iter_jsonl(path: str) -> Iterator[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def generate_test_jsonl(output_dir: str, dataset_name: str) -> str:

    test_path = os.path.join(output_dir, f"test.jsonl")
    if os.path.exists(test_path):
        return test_path

    if dataset_name in ["cwq", "webqsp"]:
        dataset = load_hf_dataset(dataset_name, split="test")
        iterator = dataset
    elif dataset_name in ["metaqa-1-hop", "metaqa-2-hop", "metaqa-3-hop"]:
        iterator = load_metaqa_processed_data(dataset_name, split="test")
    else:
        raise ValueError(f"Unsupported dataset for test generation: {dataset_name}")

    num_written = 0
    with open(test_path, "w", encoding="utf-8") as f:
        for sample in tqdm(iterator, desc=f"Generating test jsonl for {dataset_name}"):
            sid = sample.get("id")
            question = _ensure_question_mark(sample.get("question"))
            start_entity_list = sample.get("q_entity") or []
            if not isinstance(start_entity_list, list):
                start_entity_list = [start_entity_list]

            for start_entity in start_entity_list:
                user_content = path_gen_prompt.format(question=question, start_entity=start_entity)
                f.write(
                    json.dumps(
                        {
                            "id": sid,
                            "question": question,
                            "start_entity": start_entity,
                            "messages": [{"role": "user", "content": user_content}],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                num_written += 1

    print(f"Wrote {num_written} test samples to {test_path}")
    return test_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", required=True, type=str, help="train_mil.py top*.jsonl file")
    parser.add_argument("--output_dir", required=True, type=str, help="output directory")
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="top-k paths per question to use (0 means use all in input)"
    )
    args = parser.parse_args()

    dataset_name = None
    try:
        dataset_name = get_dataset_name_from_path(args.input_file)
    except Exception:
        dataset_name = "unknown"

    fixed_hop = None
    if "metaqa" in dataset_name:
        fixed_hop = get_metaqa_hop(dataset_name)

    output_dir = os.path.join(args.output_dir, dataset_name)
    os.makedirs(output_dir, exist_ok=True)

    generate_test_jsonl(output_dir, dataset_name)

    output_filename = os.path.join(output_dir, f"train_top{args.k}.jsonl")
    if os.path.exists(output_filename):
        raise FileExistsError(f"Output file already exists: {output_filename}")

    print(f"Dataset: {dataset_name}")
    print(f"Input:   {args.input_file}")
    print(f"Output:  {output_filename}")
    print(f"k:       {args.k}")
    if fixed_hop is not None:
        print(f"Fixed hop: {fixed_hop}")

    num_written = 0
    with open(output_filename, "w", encoding="utf-8") as outf:
        for item in tqdm(_iter_jsonl(args.input_file), desc="Converting"):
            question = _ensure_question_mark(item.get("question"))
            start_entity = item.get("start_entity")
            paths = item.get("paths") or []

            if not isinstance(paths, list):
                continue

            if args.k != 0:
                paths = paths[: args.k]

            for path in paths:
                if not path:
                    continue
                if fixed_hop is not None and len(path) != fixed_hop:
                    continue
                if not isinstance(path, list):
                    continue

                user_content = path_gen_prompt.format(question=question, start_entity=start_entity)
                assistant_content = f"{PATH_START_TOKEN}{REL_SEP_TOKEN.join(path)}{PATH_END_TOKEN}"

                outf.write(
                    json.dumps(
                        {
                            "messages": [
                                {"role": "user", "content": user_content},
                                {"role": "assistant", "content": assistant_content},
                            ]
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                num_written += 1

    print(f"Wrote {num_written} SFT samples")


if __name__ == "__main__":
    main()
        

    


                
        

        
        




















    



