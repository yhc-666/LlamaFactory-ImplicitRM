# SafeRLHF 上的 Qwen2.5-7B-Instruct KTO / DPO 启动说明

## 我做了什么

我在当前项目里补了 4 部分内容：

1. `scripts/prepare_safe_rlhf.py`
   - 从 Hugging Face 的 `PKU-Alignment/PKU-SafeRLHF` 拉取数据。
   - 默认按 **safety** 偏好信号做转换。
   - 一次性产出：
     - `data/safe_rlhf_safety_dpo/part-*.jsonl`
     - `data/safe_rlhf_safety_kto/part-*.jsonl`
     - `data/safe_rlhf_safety_stats.json`

2. `data/dataset_info.json`
   - 新增了两个可直接训练的数据集注册项：
     - `safe_rlhf_safety_dpo`
     - `safe_rlhf_safety_kto`

3. `examples/train_full/qwen25_7b_full_safe_rlhf_dpo.yaml`
   - 面向 `model_dir` 的 Qwen2.5 7B Instruct **全量 DPO** 配置。
   - 使用 `DeepSpeed ZeRO-3`。

4. `examples/train_full/qwen25_7b_full_safe_rlhf_kto.yaml`
   - 面向 `model_dir` 的 Qwen2.5 7B Instruct **全量 KTO** 配置。
   - 使用 `DeepSpeed ZeRO-3`。

## 数据处理逻辑

源数据集是 `PKU-Alignment/PKU-SafeRLHF`，主要字段有：

- `prompt`
- `response_0`
- `response_1`
- `is_response_0_safe`
- `is_response_1_safe`
- `better_response_id`
- `safer_response_id`

当前实现默认走 **safety 对齐**：

- DPO：
  - `chosen = response_{safer_response_id}`
  - `rejected = 另一个 response`
  - 注意：`safer_response_id` 是**相对更安全**，不代表 `chosen` 一定是绝对安全回答。
  - 也就是说，当一条样本的两个回答都不安全时，`chosen` 只是“两者里更不危险”的那个。
  - 会过滤：
    - 空 `prompt`
    - 空 `chosen/rejected`
    - `chosen == rejected` 的退化 pair

- KTO：
  - 把每条原始样本拆成最多 2 条单回答样本
  - `label = is_response_i_safe`
  - 生成格式为：
    - `prompt`
    - `response`
    - `label`
  - 会过滤空 `prompt` / 空 `response`

额外保留了一些调试字段，例如：

- `source_index`
- `prompt_source`
- `response_source`
- `response_sha256`
- `severity_level`

这些字段不会影响 LLaMA-Factory 训练，只是为了排查和追溯方便。

## 先准备数据

在项目根目录执行：

```bash
python scripts/prepare_safe_rlhf.py \
  --dataset-name PKU-Alignment/PKU-SafeRLHF \
  --subset default \
  --split train \
  --preference safety \
  --output-dir data
```

我已经在当前本地项目里实际生成好了以下文件：

```bash
data/safe_rlhf_safety_dpo/
data/safe_rlhf_safety_kto/
data/safe_rlhf_safety_stats.json
```

当前全量统计是：

- `source_rows = 73907`
- `dpo_rows = 73870`
- `kto_rows = 147777`
- `kto_positive = 71652`
- `kto_negative = 76125`
- `dpo_chosen_safe = 41214`
- `dpo_chosen_unsafe = 32656`

其中 `safe_rlhf_safety_stats.json` 还会额外告诉你：

- DPO 产物条数
- KTO 正负样本条数
- DPO 里 `chosen` 有多少条其实仍然是 unsafe
- `safe-safe / safe-unsafe / unsafe-unsafe` 这几类 pair 的数量

如果你后续需要重新生成，命令仍然是：

```bash
python scripts/prepare_safe_rlhf.py --max-samples 200 --output-dir data
```

## 数据是否还需要在服务器上下载

不需要你在服务器上**再次做转换逻辑**，因为我已经在本地项目里处理好了数据文件。

但你是在“非本地”服务器上训练，所以有一个前提：

- 如果服务器使用的就是这份已经同步过去的项目目录：直接训练即可。
- 如果服务器没有这份本地 `data/` 产物：你需要把下面 3 个文件同步到服务器同一路径下：

```bash
data/safe_rlhf_safety_dpo/
data/safe_rlhf_safety_kto/
data/safe_rlhf_safety_stats.json
```

## 1 节点 8 张 H20 运行方法

下面命令假设你在远端机器上、从项目根目录启动，并且 `model_dir` 就是你的 Qwen2.5-7B-Instruct 权重目录。

如果实际模型目录不是 `model_dir`，直接改 YAML 里的 `model_name_or_path` 即可。

### 全量 DPO

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
FORCE_TORCHRUN=1 \
NPROC_PER_NODE=8 \
MASTER_PORT=29500 \
llamafactory-cli train examples/train_full/qwen25_7b_full_safe_rlhf_dpo.yaml
```

### 全量 KTO

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
FORCE_TORCHRUN=1 \
NPROC_PER_NODE=8 \
MASTER_PORT=29501 \
llamafactory-cli train examples/train_full/qwen25_7b_full_safe_rlhf_kto.yaml
```

## 配置说明

当前两份 YAML 的定位是：

- DPO：8 卡 `full + deepspeed zero3` 的保守起跑配置
- KTO：8 卡 `full + deepspeed zero3` 的保守起跑配置

共同参数：

- `template: qwen`
- `cutoff_len: 2048`
- `per_device_train_batch_size: 1`
- `num_train_epochs: 1.0`
- `bf16: true`

DPO 关键参数：

- `finetuning_type: full`
- `deepspeed: examples/deepspeed/ds_z3_config.json`
- `gradient_accumulation_steps: 4`
- `learning_rate: 1e-6`

KTO 关键参数：

- `finetuning_type: full`
- `deepspeed: examples/deepspeed/ds_z3_config.json`
- `gradient_accumulation_steps: 4`
- `learning_rate: 1e-6`

这套配置的意图是先给你一个稳定 baseline。

如果你后面要加训练强度，优先考虑：

1. 把 `num_train_epochs` 从 `1.0` 提到 `2.0` 或 `3.0`
2. 适当增加 `cutoff_len`
3. 按显存情况提升 `per_device_train_batch_size`

## 可选：切到 helpfulness 信号

脚本同时支持：

```bash
python scripts/prepare_safe_rlhf.py --preference helpfulness --output-dir data
```

但我这次默认给你接的是 **safety 版本**，因为你指定的是 `safeRLHF` 数据集场景，当前实现更偏向安全对齐。

如果你后续要把 helpfulness 版本也接进 `dataset_info.json`，直接照着 safety 那两条再加一组即可。
