#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-$(cd "${PROJECT_ROOT}/../.." && pwd)}"
MS_SWIFT_ROOT="${MS_SWIFT_ROOT:-${WORKSPACE_ROOT}/ms-swift}"
CONFIG_FILE="${CONFIG_FILE:-${PROJECT_ROOT}/code/RL/configs/grpo_3b.env}"

set -a
source "${CONFIG_FILE}"
set +a

MODEL_PATH="${MODEL_PATH//\/path\/to\/your\/workspace/${WORKSPACE_ROOT}}"
DATASET_PATH="${DATASET_PATH//\/path\/to\/your\/workspace/${WORKSPACE_ROOT}}"
OUTPUT_DIR="${OUTPUT_DIR//\/path\/to\/your\/workspace/${WORKSPACE_ROOT}}"

export PYTHONPATH="${MS_SWIFT_ROOT}:${PROJECT_ROOT}/code:${PYTHONPATH:-}"
export VP_NLI_MODEL="${NLI_MODEL}"
export VP_NLI_DEVICE="${NLI_DEVICE}"
export VP_MAX_REASKS="${MAX_REASKS}"
export VP_COMPARATIVE_LAMBDA="${COMPARATIVE_LAMBDA}"
export VP_COMPARATIVE_EMA_DECAY="${COMPARATIVE_EMA_DECAY}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

NPROC_PER_NODE="${NPROC_PER_NODE:-8}" \
MAX_PIXELS="${MAX_PIXELS:-602112}" \
swift rlhf \
  --rlhf_type grpo \
  --model "${MODEL_PATH}" \
  --tuner_type full \
  --dataset "${DATASET_PATH}" \
  --load_from_cache_file true \
  --external_plugins "${PROJECT_ROOT}/code/RL/comparative_grpo_plugin.py" \
  --reward_funcs vp_surface vp_comparative \
  --reward_weights 1.0 0.0 \
  --use_vllm true \
  --vllm_mode colocate \
  --vllm_gpu_memory_utilization 0.55 \
  --vllm_tensor_parallel_size 1 \
  --vllm_max_model_len 8192 \
  --torch_dtype bfloat16 \
  --attn_impl flash_attn \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --learning_rate 2.0e-6 \
  --warmup_ratio 0.03 \
  --max_length 8192 \
  --max_completion_length 1024 \
  --num_generations 8 \
  --temperature 1.0 \
  --top_p 0.9 \
  --logging_steps 1 \
  --save_steps 250 \
  --save_total_limit 2 \
  --output_dir "${OUTPUT_DIR}" \
  --system "${PROJECT_ROOT}/code/RL/configs/system_prompt.txt" \
  --deepspeed zero3 \
  --offload_model true \
  --offload_optimizer true \
  --sleep_level 1 \
  --log_completions true \
  --report_to tensorboard \
  --loss_type grpo \
  --advantage_estimator grpo \
  "$@"
