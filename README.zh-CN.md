# Qwen3.5-Embedding-Finetune

[English](README.md) | **简体中文**

一个面向 **Qwen3.5-0.8B** 的 embedding 精调工具，输出 **1024 维**、支持 MRL 截断，
用于 agent 记忆检索场景（短关键词 query，长且嘈杂的对话切片作为文档）。

它最初是为 agent memory 搜索写的，但各部分都是通用的：多正例对比训练、真有效 batch 的
gradient cache、双形态（raw/clean）文档、严格的假负例控制。

> 仓库只包含**训练脚本**，不含私有语料、checkpoint 与评测脚本。训练好的模型单独发布在
> Hugging Face Hub：
> [`Rebine/Etsu-Embedding-0.8B-Memory`](https://huggingface.co/Rebine/Etsu-Embedding-0.8B-Memory)。

---

## 为什么用这个训练脚本

| 特性 | 做什么 | 为什么重要 |
| --- | --- | --- |
| **多正例 InfoNCE** | `-log(Σ_{p∈P} exp(s/T) / Σ_{d∈allowed} exp(s/T))` | 一条 query 往往有多个合法答案。用 `labels=arange(B)` 会强迫模型只选一个、惩罚其余正例。 |
| **Gradient cache** | 对整个有效 batch 做两段式前向/反向 | 普通梯度累积只是把 micro-batch 平均，softmax 分母始终看不到有效 batch。实测梯度方向差 **68%**（micro 8 × accum 8）；两段式能复现真正的 batch（cos **0.9993**），代价约 1.6× 墙钟。 |
| **允许集掩码** | 所有正例、`neg_mask`、全部近重复（副本类 + 兄弟边）都从分母排除 | 对话语料里，近重复切片是假负例的第一来源。 |
| **双形态文档** | `--doc-form raw\|clean\|dual` | 索引里存的是原始文本，而原始文本充满 `status:` / `confidence:` / 寒暄等噪声。dual 模式下正例**和负例**都展开成两种形态，模型学不到格式捷径。 |
| **正例轮转** | 每条 query 每步带 K=2 条正例，按 epoch 确定性轮转 | 随机 K=1 三个 epoch 只覆盖约 67% 的正例；轮转能覆盖约 94%，代价 1.4×。 |
| **MRL loss** | 在 128/256/512/768/1024 各算一次 InfoNCE 后平均 | 每个前缀都保持可用，推理时可以截断 1024 维向量。 |
| **可断点续训** | 从 `step_*.pt` 续跑、墙钟上限、epoch 末导出 | 为会被抢占的租用 GPU 机器设计。 |

## 默认配方

```text
基座              Qwen/Qwen3.5-0.8B-Base
输出维度          1024（MRL：128 / 256 / 512 / 768 / 1024）
损失              多正例 InfoNCE，T = 0.02
有效 batch        64 = micro 8 × accum 8（gradient cache）
lr / wd           3e-6 / 0.01，warmup 5%，cosine 衰减
epochs            3
max_length        2048（右 padding，last-token pooling）
attention         sdpa
梯度检查点        reentrant（必须开；长序列关掉直接 OOM）
query 前缀        "Instruct: Given a query, retrieve relevant passages that answer the query\nQuery: "
文档前缀          无
```

默认值是在 40 GB A100 上测的。最长文档（约 1,900 token）下 micro-batch 16 会 OOM，
micro-batch 8 峰值约 32.8 GB。

## 快速开始

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) 合成玩具数据 + 数据/采样/掩码自检（纯 CPU，不加载模型）
python examples/make_toy_data.py
python train_finetune.py --selfcheck

# 2) 冒烟（加载模型，20 个优化步）
python train_finetune.py --model Qwen/Qwen3.5-0.8B-Base \
    --max-steps 20 --out-dir runs/smoke

# 3) 正式训练
python train_finetune.py --model Qwen/Qwen3.5-0.8B-Base \
    --data-dir data --out-dir runs/v1
```

每个 epoch 会写一个 checkpoint、一个 HF 导出目录，以及一份 `embedding_config.json`。
后者是**推理契约**（池化位置、padding 方向、截断策略、MRL 顺序、instruction 模板），
应当作为产物的一部分一起分发。

如果你有自己的评测脚本，用 `--eval-script /path/to/eval.py` 传入；训练器会在每个 epoch 后
以 `--model <export> --sets <...> --out <...> --cache-dir <...> --attn sdpa [--instruction ...]`
调用它。

## 数据格式

详见 [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md)。`--data-dir` 下大致是：

```text
train/documents_dual.jsonl   {chunk_id, form: "raw"|"clean", text}
train/split_train.jsonl      {pair_id, query, positives: [chunk_id], negative, neg_mask, tier}
train/split_valid.jsonl      同结构（只用来算 train 比例）
external/train/*_train.jsonl {id, query, positives: [doc_id], negatives: [doc_id]}
external/corpora/*_documents.jsonl  {doc_id, text}
classes/dup_classes.tsv      可选：chunk_id <TAB> duplicate_class
classes/exclusion.jsonl      可选：{chunk_id, brother_ids: [...]}
```

两个 `classes/` 文件是可选的，但强烈建议提供。缺了它们，禁止集会退化为
`positives ∪ neg_mask`，并打印一条警告。

## 参考结果

在一个私有 agent 记忆库上精调（7,938 个 chunk，8k+ query）。Recall@6：

| 集合 | Qwen3-Embedding-0.6B | 基座（init） | 本精调 |
| --- | --- | --- | --- |
| 内域 valid（913） | .704 | .562 | **.835** |
| 黄金集（100） | .690 | .610 | **.780** |
| LoCoMo（英） | **.744** | .589 | .675 |
| LoCoMo（中） | **.722** | .557 | .623 |

模型在内域和中文公开检索（C-MTEB，比早前配方 +8.4 pp，8/8 项上升）上明显更强，但在
**LoCoMo 式长对话记忆检索上落后**。这是数据形态问题，不是 loss 或量化问题：训练 query 是
短关键词串，LoCoMo 的 query 是完整自然语言问句。

## 注意事项

* **部署时 instruction 必须一致。** 训练用了上面的前缀；向量库若不加，分数会明显下降。
* **必须右 padding。** `last_token_pool` 取最后一个非 pad 位置；左 padding 或不当截断会
  悄悄改变池化对象。
* **截断是正确性问题。** last-token pooling 下，被截断的文档由"恰好落在上限的那个 token"
  表示。`max_length` 要覆盖真实 p100，或者预先切好文档。
* **不要用 cos 判断量化好坏。** query 侧 cos 可能掉很多，但检索召回不变（误差是系统性的）。
* **不要只看训练 loss 选 checkpoint。** 用留出检索集；batch=64 时 loss 的批间噪声很大。

## 许可证

代码 Apache-2.0。模型权重与基座模型以各自的许可证为准。
