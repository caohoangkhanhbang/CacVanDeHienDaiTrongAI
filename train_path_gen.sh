#!/bin/bash

DATASET_NAME=('webqsp' 'cwq' 'metaqa-1-hop' 'metaqa-2-hop' 'metaqa-3-hop')
EPOCHS=5
MODEL_NAME="meta-llama/Meta-Llama-3.1-8B-Instruct"
#MODEL_NAME="Qwen/Qwen2.5-7B-Instruct"

for SETTING in "${SETTING_LIST[@]}"; do
    echo "Training with setting: $SETTING"

    DATASET_PATH=""
    OUTPUT_DIR=""

    swift sft \
        --model "$MODEL_NAME" \
        --train_type lora \
        --dataset "$DATASET_PATH" \
        --torch_dtype bfloat16 \
        --num_train_epochs $EPOCHS \
        --per_device_train_batch_size 16 \
        --learning_rate 5e-5 \
        --lora_rank 16 \
        --lora_alpha 32 \
        --target_modules all-linear \
        --gradient_accumulation_steps 1 \
        --save_strategy epoch \
        --logging_steps 1 \
        --max_length 1024 \
        --output_dir "$OUTPUT_DIR" \
        --warmup_ratio 0.05 \
        --dataloader_num_workers 2 \
        --use_hf True \
        --add_version False

done
