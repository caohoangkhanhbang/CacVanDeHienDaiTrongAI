import os
import json
from argparse import ArgumentParser
from swift.infer_engine import TransformersEngine, RequestConfig, InferRequest
from swift import get_template, BaseArguments
from swift.utils import safe_snapshot_download
from utils.file_utils import load_jsonl


def main(args):
    lora_path = args.ckpt_dir

    if not lora_path:
        raise ValueError("--ckpt_dir is required")

    if "cwq" in lora_path:
        dataset_name = "cwq"
    elif "webqsp" in lora_path:
        dataset_name = "webqsp"   
    elif "metaqa-1-hop" in lora_path:
        dataset_name = "metaqa-1-hop"
    elif "metaqa-2-hop" in lora_path:
        dataset_name = "metaqa-2-hop"
    elif "metaqa-3-hop" in lora_path:
        dataset_name = "metaqa-3-hop"
    else:
        raise ValueError(f"Cannot infer dataset name from ckpt_dir: {lora_path}")

    output_dir = os.path.join(lora_path, "infer_result")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    output_filename = args.output_file or os.path.join(output_dir, f"test_gen_path_beam{args.num_beams}.jsonl")

    infer_dataset_path = args.infer_file or f"data/path_gen_sft_data_final/{dataset_name}/test.jsonl"
    infer_dataset = load_jsonl(infer_dataset_path)

    num_gen_ids = []
    if os.path.exists(output_filename):
        
        with open(output_filename, 'r') as f:
            for line in f:
                line_data = json.loads(line)
                num_gen_ids.append(line_data['id'])

        if len(num_gen_ids) == len(infer_dataset):
            print(f"Output file {output_filename} already exists and contains generated paths for all samples. Skipping inference.")
            return
        else:
            print(f"Output file {output_filename} already exists and contains generated paths for {len(num_gen_ids)} samples. Continuing inference for remaining samples.")

    infer_requests = [InferRequest(messages=data['messages']) for data in infer_dataset if data['id'] not in num_gen_ids]
    infer_data = [data for data in infer_dataset if data['id'] not in num_gen_ids]

    if not infer_requests:
        print("No remaining samples to infer.")
        return

    # model loading
    request_config = RequestConfig(max_tokens=1024, num_beams=args.num_beams, n=args.num_beams, temperature=0.0)
    adapter_path = safe_snapshot_download(lora_path)
    model_args = BaseArguments.from_pretrained(adapter_path)
    engine = TransformersEngine(model_args.model, adapters=[adapter_path], use_hf=True, max_batch_size=32)
    template = get_template(engine.processor, model_args.system, template_type=model_args.template)
    engine.template = template


    resp_list = engine.infer(infer_requests, request_config, use_tqdm=True)
    result = []

    for i, resp in enumerate(resp_list):

        num_input_token = resp.usage.prompt_tokens
        num_output_token = resp.usage.completion_tokens

        result.append({
            "id": infer_data[i]['id'],
            "question": infer_data[i]['question'],
            "start_entity": infer_data[i]['start_entity'],
            "predictions": [choice.message.content for choice in resp.choices],
            "num_input_token": num_input_token,
            "num_output_token": num_output_token
        })

    if len(num_gen_ids) > 0:
        with open(output_filename, 'r') as f:
            existing_data = [json.loads(line) for line in f]
        result = existing_data + result
        def _sort_key(x):
            try:
                return int(str(x.get('id', '')).split("_")[-1])
            except Exception:
                return str(x.get('id', ''))

        result = sorted(result, key=_sort_key)
            
    with open(output_filename, 'w') as f:
        for item in result:
            f.write(json.dumps(item) + "\n")



if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--ckpt_dir", type=str, required=True, help="Path to the LoRA checkpoint directory")
    parser.add_argument("--num_beams", type=int, default=5, help="Number of beams for beam search")
    parser.add_argument(
        "--infer_file",
        type=str,
        default=None,
        help="Path to inference JSONL (e.g., test.jsonl). If not set, defaults to data/path_gen_sft_data_final/<dataset>/test.jsonl",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Path to output JSONL. If not set, defaults to <ckpt_dir>/infer_result/test_gen_path_beam{num_beams}.jsonl",
    )
    args = parser.parse_args()

    print(f"Using checkpoint directory: {args.ckpt_dir}")
    main(args)

