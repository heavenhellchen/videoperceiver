# VideoPerceiver 论文复现

本目录根据论文正文复现 VideoPerceiver 的两阶段训练流程：

- `SFT/`：基于 LlamaFactory 的 Qwen2.5-VL 全参数监督微调，并在第 16 个 LLM block 上加入三路中间层对比学习。
- `RL/`：基于 ms-swift 的 GRPO，增加完整视频与 key-information-absent 视频的配对 rollout、质量比较奖励、EMA baseline 和 re-answer 机制。
- `tools/`：从原始视频与标注生成完整/缺失视频对、SFT manifest 和 RL JSONL。
- `common/`：关键帧构造、BLIP-2 相似度、NLI/精确匹配质量函数等公共实现。

所有示例中的匿名工作区路径均写作 `/path/to/your/workspace/`。启动脚本会从自身位置推导实际工作区，因此正常运行时通常不需要修改已提交配置。

## 1. 论文方法与代码映射

### 1.1 Key-Information-Absent Video Construction

`tools/prepare_data.py` 和 `common/video_processing.py` 实现：

1. 从 caption 提取细粒度动作/瞬态事件关键词 `K`。可直接读取人工关键词，也可使用启发式或 OpenAI-compatible 接口。
2. 使用 BLIP-2 image-text retrieval 计算每帧与关键词集合的相似度。
3. 按论文公式 (2) 选择相似度序列的局部极大值作为关键帧。
4. 将关键帧替换为其前一帧；第一帧为关键帧时保持不变。
5. 对瞬态事件样本增加非关键帧比例，使关键事件占比不高于 `0.05`。若已有更长的原始上下文，建议在 raw manifest 中直接使用包含非事件上下文的完整视频；当前工具在只有事件中心 clip 时采用确定性的非关键帧重复扩展作为后备方案。

### 1.2 Intermediate-Layer Contrastive Learning

`SFT/train_sft.py` 每个 batch 构造四路输入：

- 完整视频监督分支：计算主 SFT loss，并在回答 token 之前的 prompt 边界读取第 16 层全局表征 `e_v`，防止参考答案泄漏到视觉对比目标。
- 完整视频 dropout 分支：再次前向并施加显式 stochastic dropout，得到 SimCSE 风格正样本 `e_v_tilde`。显式 dropout 可避免 backbone 原始 dropout 配置为零时两个视图完全相同。
- 缺失视频分支：得到 hard negative `e_v_absent`。
- 关键词文本分支：得到文本表征 `e_t`。

实现的损失对应论文公式 (5)–(8)：

```text
L_CL = (L_v2v + L_t2v + L_v2t) / 3
L_total = L_SFT + 0.1 * L_CL
```

论文给出的 SFT 主学习率为 `2e-4`、对比学习率为 `1e-4`。由于语言模型参数被两个目标共享，代码通过梯度缩放让对比损失流入共享 backbone 的有效学习率为 `1e-4`，同时对比投影头使用独立的 `1e-4` optimizer group。

### 1.3 Comparative GRPO

`RL/comparative_grpo_plugin.py` 对 ms-swift 的 `GRPOTrainer` 做运行时扩展：

1. 对完整视频采样 `G` 个回答。
2. 使用同一策略、同一问题和缺失视频再采样 `G` 个回答。
3. closed-ended 问题使用归一化 exact match；open-ended 问题使用 NLI entailment probability。
4. 按论文公式 (9) 对每组 `G` 个质量差取平均，得到 `R_comp`。
5. 当 `R_comp <= 0` 时，在问题后附加 `Re-answer with attention to fine-grained visual details.` 并重新采样，直到奖励为正或达到最大重试次数。
6. 按论文公式 (10) 使用跨 step 的 EMA 作为 `b_comp`，并按公式 (11) 计算：

```text
A_total = A_base + lambda * (R_comp - b_comp)
```

7. 仍未获得正比较奖励的组将 advantage 置零，符合论文“仅在模型表现出区分性知觉时更新”的描述。

`vp_surface` 是论文所述的 base reward 近似，综合长度、结尾格式、词汇重复和无视觉能力声明；`vp_comparative` 仅用于记录比较奖励，实际 `A_comp` 在 GRPO group normalization 之后显式加入，避免组内常数奖励被标准 GRPO 均值中心化抵消。

## 2. 目录结构

```text
code/
├── README.md
├── requirements-extra.txt
├── common/
│   ├── quality.py
│   └── video_processing.py
├── tools/
│   ├── prepare_data.py
│   └── validate_manifests.py
├── SFT/
│   ├── train_sft.py
│   ├── configs/
│   │   ├── ds_z3_config.json
│   │   ├── qwen2_5_vl_3b.yaml
│   │   └── qwen2_5_vl_7b.yaml
│   └── scripts/
│       ├── train_3b.sh
│       └── train_7b.sh
└── RL/
    ├── comparative_grpo_plugin.py
    ├── configs/
    │   ├── grpo_3b.env
    │   ├── grpo_7b.env
    │   └── system_prompt.txt
    └── scripts/
        ├── train_3b.sh
        └── train_7b.sh
```

## 3. 源代码版本与环境

本实现针对以下本地源码接口编写：

- LlamaFactory commit：`436d26bc28b7c6422c89b63064c5a87e258ed73e`
- ms-swift commit：`8d1e071d5e9035f5e4a8e684ae652c326175e362`

建议 SFT 和 RL 使用两个独立 Python 环境，避免训练框架依赖互相覆盖。

### 3.1 SFT 环境

```bash
python -m venv /path/to/your/workspace/.venv-vp-sft
source /path/to/your/workspace/.venv-vp-sft/bin/activate
pip install -U pip
pip install -e /path/to/your/workspace/LlamaFactory
pip install -r /path/to/your/workspace/LlamaFactory/requirements/deepspeed.txt
pip install qwen_vl_utils
pip install -r /path/to/your/workspace/AAAI2027/VideoPerceiver/code/requirements-extra.txt
```

### 3.2 RL 环境

```bash
python -m venv /path/to/your/workspace/.venv-vp-rl
source /path/to/your/workspace/.venv-vp-rl/bin/activate
pip install -U pip
pip install -e /path/to/your/workspace/ms-swift
pip install deepspeed qwen_vl_utils
pip install -r /path/to/your/workspace/AAAI2027/VideoPerceiver/code/requirements-extra.txt
```

若启用启动脚本中的 `--attn_impl flash_attn`，还需按当前 CUDA/PyTorch 版本安装匹配的 `flash-attn`。若无法安装，可从 RL 启动脚本中删除该参数。

## 4. 准备 VideoPerceiver-80K 风格数据

论文使用 HMDB51、CelebV-HQ 和 MM-AU，并通过 GPT-4/GPT-4o 生成 caption 和 temporal QA。由于论文正文不附带 80K 清单、生成 prompt 全文和过滤器规则，本仓库不伪造原始数据，而提供可重复的数据构建管线。

### 4.1 Raw JSONL 格式

参见 `examples/raw_data.example.jsonl`。每行至少需要：

```json
{
  "id": "sample_id",
  "video": "/path/to/your/workspace/datasets/example.mp4",
  "source": "HMDB51",
  "caption": "A person snaps their fingers twice.",
  "keywords": ["snaps fingers twice"],
  "annotations": [
    {
      "question": "How many times does the person snap their fingers?",
      "answer": "Twice.",
      "answer_type": "count"
    }
  ]
}
```

可选字段：

- `key_frame_indices`：已知关键帧时直接提供，可跳过 BLIP-2 定位。
- `transient: true`：启用关键事件占比 `<=5%` 的稀疏化。
- `qa_pairs`：`annotations` 的别名。
- 单条 `question`、`answer`、`answer_type`：没有 annotations 时使用。

`answer_type` 建议使用 `closed`、`multiple_choice`、`count`、`boolean` 或 `open`。前四类在 RL 中使用 exact match，`open` 使用 NLI。

### 4.2 运行预处理

提供关键词或关键帧的最低成本模式：

```bash
source /path/to/your/workspace/.venv-vp-sft/bin/activate
python /path/to/your/workspace/AAAI2027/VideoPerceiver/code/tools/prepare_data.py \
  --input /path/to/your/workspace/AAAI2027/VideoPerceiver/data/raw/train.jsonl \
  --output-dir /path/to/your/workspace/AAAI2027/VideoPerceiver/data/processed \
  --keyword-backend provided \
  --device cuda
```

若 raw 数据没有 `keywords`，可使用本地启发式：

```bash
python /path/to/your/workspace/AAAI2027/VideoPerceiver/code/tools/prepare_data.py \
  --input /path/to/your/workspace/AAAI2027/VideoPerceiver/data/raw/train.jsonl \
  --output-dir /path/to/your/workspace/AAAI2027/VideoPerceiver/data/processed \
  --keyword-backend heuristic
```

若需要复现论文的 LLM 关键词抽取，可连接 OpenAI-compatible 服务：

```bash
export VP_KEYWORD_API_KEY=YOUR_API_KEY
export VP_KEYWORD_API_BASE=https://your-compatible-endpoint/v1
export VP_KEYWORD_MODEL=YOUR_MODEL_NAME
python /path/to/your/workspace/AAAI2027/VideoPerceiver/code/tools/prepare_data.py \
  --input /path/to/your/workspace/AAAI2027/VideoPerceiver/data/raw/train.jsonl \
  --output-dir /path/to/your/workspace/AAAI2027/VideoPerceiver/data/processed \
  --keyword-backend openai-compatible
```

输出包括：

- `sft_train.jsonl`：SFT 使用的完整/缺失视频配对数据。
- `rl_train.jsonl`：ms-swift messages 格式数据；`solution` 保存参考答案、答案类型和配对视频路径。
- `preprocess_metadata.jsonl`：关键词、关键帧、BLIP-2 分数和稀疏化统计。
- `videos/full/` 与 `videos/absent/`：完整视频和关键帧替换后的缺失视频。

校验：

```bash
python /path/to/your/workspace/AAAI2027/VideoPerceiver/code/tools/validate_manifests.py \
  --sft /path/to/your/workspace/AAAI2027/VideoPerceiver/data/processed/sft_train.jsonl \
  --rl /path/to/your/workspace/AAAI2027/VideoPerceiver/data/processed/rl_train.jsonl \
  --check-files
```

## 5. SFT 训练

论文正文参数已写入配置：

- backbone：Qwen2.5-VL-3B/7B
- 8 张 NVIDIA A100
- 主 SFT learning rate：`2e-4`
- contrastive learning rate：`1e-4`
- contrastive weight：`0.1`
- global batch size：`16 = 2 x 8`
- contrastive layer：第 16 个 LLM block

7B：

```bash
source /path/to/your/workspace/.venv-vp-sft/bin/activate
bash /path/to/your/workspace/AAAI2027/VideoPerceiver/code/SFT/scripts/train_7b.sh
```

3B：

```bash
source /path/to/your/workspace/.venv-vp-sft/bin/activate
bash /path/to/your/workspace/AAAI2027/VideoPerceiver/code/SFT/scripts/train_3b.sh
```

启动脚本默认从项目位置推导 `WORKSPACE_ROOT`。若源码不在同一工作区，可显式设置：

```bash
WORKSPACE_ROOT=/path/to/your/workspace \
LLAMAFACTORY_ROOT=/path/to/your/workspace/LlamaFactory \
bash /path/to/your/workspace/AAAI2027/VideoPerceiver/code/SFT/scripts/train_7b.sh
```

SFT 输出目录中除 Qwen2.5-VL checkpoint 外，还会保存 `contrastive_head.pt`。RL 仅需要语言/视觉模型 checkpoint；投影头是 SFT 辅助目标，不参与生成。

## 6. RL 训练

论文正文给出的 RL 参数：

- learning rate：`2e-6`
- batch size：`8`
- 训练硬件：8 张 NVIDIA A100

本实现中 `num_generations=8`，每卡 rollout batch 为 1；每个原始问题因此形成论文公式中的一组 `G=8` 回答。每个 training step 还会对缺失视频进行同规模额外 rollout，re-answer 会进一步增加生成成本。

7B：

```bash
source /path/to/your/workspace/.venv-vp-rl/bin/activate
bash /path/to/your/workspace/AAAI2027/VideoPerceiver/code/RL/scripts/train_7b.sh
```

3B：

```bash
source /path/to/your/workspace/.venv-vp-rl/bin/activate
bash /path/to/your/workspace/AAAI2027/VideoPerceiver/code/RL/scripts/train_3b.sh
```

RL 配置文件中的关键环境变量：

- `MODEL_PATH`：对应 SFT checkpoint。
- `NLI_MODEL`：open-ended 质量比较使用的 NLI 模型。
- `NLI_DEVICE`：默认 `cpu`，避免占用 rollout GPU；8 个进程会各加载一份模型。
- `MAX_REASKS`：正文只说有最大重试次数，没有给具体值；默认设为 `2`。
- `COMPARATIVE_LAMBDA`：正文公式给出 `lambda` 但未给数值；默认设为 `1.0`。
- `COMPARATIVE_EMA_DECAY`：正文给出 EMA baseline 作为示例但未给衰减率；默认设为 `0.9`。

如需降低显存，优先调整 `vllm_gpu_memory_utilization`、`vllm_max_model_len`、`max_completion_length`，或改为 LoRA。论文报告的是完整 3B/7B 模型，本配置因此默认 `tuner_type=full`。

## 7. 论文未公开细节与默认值

正文没有完整公开以下复现必要细节：SFT/RL epoch 数、InfoNCE temperature、dropout 概率、投影层维度、`lambda`、EMA decay、最大 re-answer 次数、具体 NLI checkpoint、GRPO sampling temperature、完整 80K 样本清单、GPT 标注 prompt 全文以及规则过滤器实现。

本代码将这些值全部显式放在 YAML、ENV 或环境变量中，而不是隐藏在实现里。当前默认值为：

| 参数 | 默认值 | 位置 |
|---|---:|---|
| SFT epochs | 1 | `SFT/configs/*.yaml` |
| InfoNCE temperature | 0.07 | `SFT/configs/*.yaml` |
| contrastive dropout | 0.1 | `SFT/configs/*.yaml` |
| contrastive projection size | 1024 | `SFT/configs/*.yaml` |
| GRPO `G` | 8 | `RL/scripts/*.sh` |
| `lambda` | 1.0 | `RL/configs/*.env` |
| EMA decay | 0.9 | `RL/configs/*.env` |
| max re-answer | 2 | `RL/configs/*.env` |
| NLI model | DeBERTa-v3-base MNLI/FEVER/ANLI | `RL/configs/*.env` |

这些值属于合理工程默认值，不应被误认为论文正文声明的精确设置。若作者发布官方配置，应优先替换这些默认值。

## 8. 资源预估与注意事项

- 论文报告 SFT 约 `50 GPU-hours`、RL 约 `600 GPU-hours`，均在 8 张 A100 上完成。
- SFT 每个 batch 有四次模型前向，显存和计算显著高于普通 SFT；配置默认启用 gradient checkpointing 和 ZeRO-3。
- RL 至少包含完整视频与缺失视频两套 rollout；负比较奖励还会触发 re-answer，因此实际生成量高于普通 GRPO。
- `MAX_PIXELS`、采样帧数和上下文长度会直接影响显存。若视频很长，建议先按论文任务构造短 clip 或限制 Qwen2.5-VL video token 数。
- 数据集许可证和匿名投稿规则应由使用者自行核对；不要在 manifest、日志、W&B/SwanLab 项目名或输出 checkpoint 中写入真实用户名和绝对私有路径。

## 9. 匿名检查

提交前执行：

```bash
rg -n '/mnt/workspace/|用户名|真实机构名' \
  /path/to/your/workspace/AAAI2027/VideoPerceiver/code
```

当前仓库内的固定路径均使用 `/path/to/your/workspace/`，启动脚本仅在运行时推导本机真实路径，不会把该路径写回源文件。
