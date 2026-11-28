# Qwen3.5-Embedding-Finetune

A small, opinionated fine-tuning toolkit for turning a **Qwen3.5-0.8B** base model into a
**1024-d memory-retrieval embedding model** with Matryoshka (MRL) support.

It was written for an agent-memory search workload (short keyword-style queries, long
noisy transcripts as documents), but the pieces are generic: multi-positive contrastive
training, a true-effective-batch gradient cache, dual-form (raw/cleaned) documents, and
strict false-negative control.

> This repository contains the **trainer only**. The private corpus, checkpoints and the
> evaluation harness are not part of it. A trained model is published separately on the
> Hugging Face Hub:
> [`Rebine/Etsu-Embedding-0.8B-Memory`](https://huggingface.co/Rebine/Etsu-Embedding-0.8B-Memory).

English | [简体中文](README.zh-CN.md)

---

## Why this trainer

| Feature | What it does | Why it matters |
| --- | --- | --- |
| **Multi-positive InfoNCE** | `-log(Σ_{p∈P} exp(s/T) / Σ_{d∈allowed} exp(s/T))` | One query often has several valid answers. A single `labels=arange(B)` forces one arbitrary winner and punishes the rest. |
| **Gradient cache** | Two-pass forward/backward over the whole effective batch | Plain `gradient_accumulation` only averages micro-batches, so the softmax denominator never sees the effective batch. Measured gradient-direction gap: **68%** at micro 8 × accum 8. The cache reproduces the true batch (cos **0.9993**) for ~1.6× wall clock. |
| **Allowed-set mask** | Every positive, `neg_mask`, and all near-duplicates (copy classes + sibling edges) are excluded from the denominator | Near-duplicate chunks are the #1 source of false negatives in transcript corpora. |
| **Dual-form documents** | `--doc-form raw\|clean\|dual` | The index stores raw text, but raw text is full of `status:` / `confidence:` / greeting noise. In `dual`, positives **and** negatives are expanded to both forms, so the model cannot learn a formatting shortcut. |
| **Rotation-based positive sampling** | Each query carries K=2 positives per step, rotating deterministically across epochs | Random K=1 covers only ~67% of positives in 3 epochs; rotation covers ~94% at 1.4× cost. |
| **MRL loss** | InfoNCE computed at 128/256/512/768/1024 and averaged | Every prefix stays usable, so the 1024-d vector can be truncated at inference time. |
| **Crash-safe** | Resume from `step_*.pt`, wall-clock limit, epoch-end export | Designed for rented GPU boxes that get preempted. |

## Default recipe

```text
base model        Qwen/Qwen3.5-0.8B-Base
output dim        1024 (MRL: 128 / 256 / 512 / 768 / 1024)
loss              multi-positive InfoNCE, T = 0.02
effective batch   64 = micro 8 x accum 8 (gradient cache)
lr / wd           3e-6 / 0.01, warmup 5%, cosine decay
epochs            3
max_length        2048 (right padding, last-token pooling)
attention         sdpa
grad checkpoint   reentrant (required; long sequences OOM without it)
query prefix      "Instruct: Given a query, retrieve relevant passages that answer the query\nQuery: "
document prefix   none
```

The defaults were measured on a 40 GB A100. At the longest documents (~1,900 tokens),
micro-batch 16 OOMs; micro-batch 8 peaks around 32.8 GB.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) synthetic toy dataset + data/sampler/mask self-check (CPU only, no model)
python examples/make_toy_data.py
python train_finetune.py --selfcheck

# 2) smoke run (loads the model, 20 optimizer steps)
python train_finetune.py --model Qwen/Qwen3.5-0.8B-Base \
    --max-steps 20 --out-dir runs/smoke

# 3) full run
python train_finetune.py --model Qwen/Qwen3.5-0.8B-Base \
    --data-dir data --out-dir runs/v1
```

Every epoch writes a checkpoint, an HF export directory, and an `embedding_config.json`
that pins the inference contract (pooling, padding side, truncation, MRL order,
instruction template). Treat that file as part of the artifact.

If you have your own evaluator, pass it with `--eval-script /path/to/eval.py`; the trainer
calls it after each epoch with
`--model <export> --sets <...> --out <...> --cache-dir <...> --attn sdpa [--instruction ...]`.

## Data format

See [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md). In short, under `--data-dir`:

```text
train/documents_dual.jsonl   {chunk_id, form: "raw"|"clean", text}
train/split_train.jsonl      {pair_id, query, positives: [chunk_id], negative, neg_mask, tier}
train/split_valid.jsonl      same shape (used only to compute the train fraction)
external/train/*_train.jsonl {id, query, positives: [doc_id], negatives: [doc_id]}
external/corpora/*_documents.jsonl  {doc_id, text}
classes/dup_classes.tsv      optional: chunk_id <TAB> duplicate_class
classes/exclusion.jsonl      optional: {chunk_id, brother_ids: [...]}
```

The two `classes/` files are optional but strongly recommended. Without them the forbid
set degrades to `positives ∪ neg_mask` and a warning is printed.

## Results (for reference)

Fine-tuned on a private agent-memory corpus (7,938 chunks, 8k+ queries). Recall@6:

| Set | Qwen3-Embedding-0.6B | Base (init) | This fine-tune |
| --- | --- | --- | --- |
| in-domain valid (913) | .704 | .562 | **.835** |
| golden holdout (100) | .690 | .610 | **.780** |
| LoCoMo (en) | **.744** | .589 | .675 |
| LoCoMo (zh) | **.722** | .557 | .623 |

The model wins clearly in-domain and on Chinese public retrieval (C-MTEB, +8.4 pp over an
earlier recipe, 8/8 tasks), but **loses on LoCoMo-style long conversational retrieval**.
That gap is a data-shape issue, not a loss or quantisation issue: the training queries are
short keyword strings, LoCoMo queries are full natural-language questions.

## Notes and gotchas

* **Instruction must match at deployment.** Training uses the prefix above; if your vector
  store omits it, expect a measurable drop.
* **Right padding is mandatory.** `last_token_pool` takes the last non-pad position; left
  padding or truncation without care silently changes what gets pooled.
* **Truncation is a correctness issue.** With last-token pooling, a truncated document is
  represented by whatever token happened to land at the limit. Keep `max_length` above your
  real p100, or pre-chunk documents.
* **Do not judge quantisation by cosine similarity.** Cosine on the query side can drop a
  lot while retrieval recall is unchanged (the error is systematic).
* **Do not select checkpoints on training loss alone.** Use a held-out retrieval set; loss
  is noisy at batch size 64.

## License

Apache-2.0 for the code. Model weights and the base model are governed by their own
licenses.
