#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fine-tune a Qwen3.5-0.8B base model into a 1024-d memory-retrieval embedding model.

What this trainer does differently from a vanilla single-positive InfoNCE loop
  * Multi-positive InfoNCE:
        -log( sum_{p in P} exp(s/T) / sum_{d in allowed} exp(s/T) )
    A query may legitimately have several valid answers; every one of them stays in
    the numerator, and everything else in the effective batch is a candidate.
  * Gradient cache across the effective batch. Plain gradient accumulation averages
    micro-batches, so the softmax denominator never sees the true effective batch
    (the gradient-direction gap was ~68% at 8 micro x 64 effective in our setup).
    The two-pass gradient cache here reproduces the true effective batch
    (cos 0.9993 with the one-pass reference) for roughly 1.6x wall clock.
  * Dual-form documents (`--doc-form raw|clean|dual`). The same chunk can appear
    both raw and cleaned; in `dual` mode positives AND negatives are expanded to both
    forms, and the two forms of one chunk are never negatives of each other. This
    keeps the model from latching onto formatting artefacts.
  * False-negative control. Copies / near-duplicate siblings (and the dataset's own
    `neg_mask`) are excluded from the denominator for every positive, and the batch
    sampler refuses batches whose samples share a duplicate class.
  * MRL. The loss is computed at every truncation dimension (128/256/512/768/1024)
    and averaged, so every prefix stays usable.
  * Query-side instruction prefix only, matching the deployment contract.

Usage
    # 1) tiny synthetic dataset (no real data needed)
    python examples/make_toy_data.py

    # 2) data / sampler / mask self-check (CPU only, no model)
    python train_finetune.py --selfcheck

    # 3) smoke run on a GPU box
    python train_finetune.py --model Qwen/Qwen3.5-0.8B-Base \
        --max-steps 20 --out-dir runs/smoke

    # 4) full run (3 epochs)
    nohup python -u train_finetune.py --model Qwen/Qwen3.5-0.8B-Base \
        --out-dir runs/v1 > train.log 2>&1 &
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# 默认配置（对齐 AGENT.md §4.1 + 本轮决定）
# ---------------------------------------------------------------------------
CONFIG = {
    "model_path": "Qwen/Qwen3.5-0.8B-Base",
    "init_checkpoint": "",             # optional .pt containing {"model": state_dict}
    "max_length": 2048,
    "mrl_dims": [128, 256, 512, 768, 1024],
    "use_instruction": True,           # query-side prefix, matching deployment
    "instruction": "Given a query, retrieve relevant passages that answer the query",
    "micro_batch_size": 8,             # measured: micro 16 OOMs at ~1900 tokens
    "gradient_accumulation_steps": 8,  # -> effective batch 64
    "learning_rate": 3e-6,
    "weight_decay": 0.01,
    "warmup_ratio": 0.05,
    "temperature": 0.02,
    "epochs": 3,
    "save_every_steps": 0,             # 0 = save only at epoch end
    "log_every_steps": 5,
    "seed": 42,
    "doc_form": "dual",
    "attn": "sdpa",
    "positives_per_query": 2,          # K positives per query per step (rotated, not sampled)
    "max_positives": 8,                # extras are used as forbid-only, not as positives
    "max_negatives": 4,
    "external_ratio": 0.133,           # external share of the mixed training set
    "use_gradient_cache": True,
    "grad_ckpt": "reentrant",          # required: long sequences OOM without it
    "eval_script": "",                 # optional external evaluator (see README)
}

# Overridden by --data-dir / --*-file in main().
DATA_TRAIN = "data/train/split_train.jsonl"
DATA_VALID = "data/train/split_valid.jsonl"
DATA_DOCS_DUAL = "data/train/documents_dual.jsonl"
DATA_EXTERNAL_TRAIN = "data/external/train"
DATA_EXTERNAL_CORPORA = "data/external/corpora"
CLASSES_DUP = "data/classes/dup_classes.tsv"
CLASSES_EXCL = "data/classes/exclusion.jsonl"


def log(msg: str) -> None:
    print("[{}] {}".format(time.strftime("%Y-%m-%d %H:%M:%S"), msg), flush=True)


def p(*parts) -> Path:
    return ROOT.joinpath(*parts)


def read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
def load_documents(doc_form: str):
    """返回 (内域文档表, 外部文档表)。内域：chunk_id -> {raw, clean}；外部：doc_id -> text。"""
    docs: dict[str, dict[str, str]] = {}
    for o in read_jsonl(p(DATA_DOCS_DUAL)):
        docs.setdefault(o["chunk_id"], {})[o["form"]] = o["text"]
    if not docs:
        raise SystemExit(f"{DATA_DOCS_DUAL} 读不到内容——跑到别的工作目录了？")
    if doc_form != "dual":
        docs = {k: {doc_form: v[doc_form]} for k, v in docs.items()}

    ext: dict[str, str] = {}
    ext_dir = p(DATA_EXTERNAL_TRAIN)
    if ext_dir.exists():
        for f in sorted(ext_dir.glob("*_train.jsonl")):
            for o in read_jsonl(f):
                ext[o["id"]] = o["query"]      # placeholder; text lives in corpora
    return docs, ext


def load_external_docs() -> dict[str, str]:
    """外部样本引用的正文（doc_id -> text）。外部语料没有机器书签，doc_form 恒为 raw。"""
    out: dict[str, str] = {}
    d = p(DATA_EXTERNAL_CORPORA)
    if d.exists():
        for f in sorted(d.glob("*_documents.jsonl")):
            for o in read_jsonl(f):
                out[o["doc_id"]] = o["text"]
    if not out and p(DATA_EXTERNAL_TRAIN).exists():
        raise SystemExit(
            f"{DATA_EXTERNAL_TRAIN} contains external samples but "
            f"{DATA_EXTERNAL_CORPORA} has no documents; they would be dropped silently")
    return out


def load_classes():
    """返回 (chunk→副本类id, 副本类id→成员集合, chunk→兄弟边集合)。"""
    # Both files are required together. They let the forbid set cover the duplicate
    # class and sibling edges of EVERY positive, not just the one the neg_mask was
    # built from. Without them near-duplicates silently become false negatives.
    have = [p(f).exists() for f in (CLASSES_DUP, CLASSES_EXCL)]
    if not any(have):
        log("  [warn] no duplicate/sibling files found; forbid set degrades to "
            "positives | neg_mask. Near-duplicates that land in the same batch will "
            "be treated as negatives.")
        return {}, {}, {}
    if not all(have):
        raise SystemExit(f"{CLASSES_DUP} and {CLASSES_EXCL} must be provided together")
    cls: dict[str, str] = {}
    with open(p(CLASSES_DUP), encoding="utf-8") as f:
        next(f, None)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                cls[parts[0]] = parts[1]
    members: dict[str, set] = {}
    for c, k in cls.items():
        members.setdefault(k, set()).add(c)
    excl: dict[str, list[str]] = {}
    for o in read_jsonl(p(CLASSES_EXCL)):
        excl[o["chunk_id"]] = list(o.get("brother_ids") or [])
    return cls, members, excl


def load_samples(doc_form: str, max_positives: int, external_ratio: float, seed: int):
    """统一内部与外部样本。返回 (train_samples, valid_meta, stats)。

    内部：split_train.jsonl（8,225，冻结）；外部：data/external/train/*（1,406，MIT）。
    外部按 `external_ratio` 抽（占混合后的总样本比例）。
    """
    cls, members, excl = load_classes()
    ext_docs = load_external_docs()

    internal = []
    for o in read_jsonl(p(DATA_TRAIN)):
        pos = list(o.get("positives") or [])
        if not pos:
            continue
        internal.append({
            "sid": o["pair_id"], "query": o["query"], "pos": pos,
            "neg": [o["negative"]] if o.get("negative") else [],
            "mask": list(o.get("neg_mask") or []),
            "ext": False, "tier": o.get("tier"),
        })

    external = []
    for f in sorted(p(DATA_EXTERNAL_TRAIN).glob("*_train.jsonl")):
        for o in read_jsonl(f):
            pos = [i for i in (o.get("positives") or []) if i in ext_docs]
            neg = [i for i in (o.get("negatives") or []) if i in ext_docs]
            if not pos:
                continue
            external.append({
                "sid": f"{o['id']}", "query": o["query"], "pos": pos, "neg": neg,
                "mask": [], "ext": True, "tier": o.get("source"),
            })

    # Forbid set per sample = every positive + neg_mask + near-duplicates
    # (duplicate-class members and sibling edges) of EVERY positive.
    #
    # Why it is rebuilt here instead of trusting the dataset's `neg_mask`: neg_mask
    # usually only covers the chunk the negatives were mined for. Positives added
    # later (e.g. by relevance expansion) do not carry their own near-duplicates, so
    # without this pass those chunks silently reappear as false negatives.
    for s in internal + external:
        near = set()
        if not s["ext"]:
            for c in s["pos"]:
                near |= members.get(cls.get(c), set())
                near |= set(excl.get(c, ()))
        s["forbid"] = set(s["pos"]) | set(s["mask"]) | near
        s["classes"] = {cls.get(c) for c in s["pos"] if cls.get(c)} if not s["ext"] else set()
        s["excl"] = set(s["forbid"]) if not s["ext"] else set()

    # External samples are sampled at the same train fraction as the internal set,
    # so the external share stays consistent with the internal train/valid split.
    train_frac = 1.0
    valid_file = p(DATA_VALID)
    if valid_file.exists():
        n_valid = sum(1 for _ in read_jsonl(valid_file))
        n_all = len(internal) + n_valid
        train_frac = len(internal) / max(1, n_all)
    if external and external_ratio > 0:
        n_ext = min(int(round(len(external) * train_frac)), len(external))
        rng = random.Random(seed)
        external = rng.sample(external, n_ext)

    stats = {
        "internal": len(internal), "external": len(external),
        "external_share": round(len(external) / max(1, len(internal) + len(external)), 4),
        "internal_train_frac": round(train_frac, 4),
        "pos_over_cap": sum(1 for s in internal if len(s["pos"]) > max_positives),
        "pos_median": statistics.median([len(s["pos"]) for s in internal]) if internal else 0,
        "pos_max": max([len(s["pos"]) for s in internal], default=0),
    }
    return internal + external, stats


def variants(key: str, doc_form: str, docs: dict, ext_docs: dict):
    """一个 chunk 在不同 doc-form 下展开成的 (基准key, text) 列表。

    基准 key 必须由这里给出，**不能用 `key.split("#")[0]` 现推**——外部 doc_id 本身就含
    `#`（`lme:...:answer_x#3`），切了就跟样本里的 id 对不上，掩码会静默失效。
    """
    if key in ext_docs:
        return [(key, ext_docs[key])]
    d = docs.get(key)
    if not d:
        return []
    if doc_form == "dual":
        return [(key, d["raw"]), (key, d["clean"])]
    return [(key, d[doc_form])]


# ---------------------------------------------------------------------------
# 批组装
# ---------------------------------------------------------------------------
def assemble(batch_samples, k_pos, doc_form, docs, ext_docs, max_negatives, rot: int = 0):
    """把 K 条样本展开成一次有效 batch 的候选集。

    正例按**轮转**取而不是随机取：第 e 个 epoch 从第 `e*K` 条开始取 K 条。
    原因：随机抽时每个样本 3 epoch 只出现 ~2.9 次，从 |P| 条里抽 1 条，
    期望只覆盖 2.27/4 —— 43% 的正例从头到尾没被用到。轮转是确定性、可续训的免费改进。

    返回 dict，其中 pos_mask / forbid 都是 (B, P+N) 的形状，直接喂给 loss。
    """
    queries, pos, neg = [], [], []
    owner_p, owner_n = [], []
    pos_mask_rows, forbid_rows = [], []
    pos_keys, neg_keys = [], []
    n_missing = 0

    for i, s in enumerate(batch_samples):
        queries.append(s["query"])
        plist = s["pos"]
        k = min(k_pos, len(plist))
        if k == len(plist):
            chosen = list(plist)
        else:
            start = rot % len(plist)
            chosen = [plist[(start + j) % len(plist)] for j in range(k)]
        mine = set()
        for c in chosen:
            for base, text in variants(c, doc_form, docs, ext_docs):
                if not text:
                    n_missing += 1
                    continue
                mine.add(len(pos))          # 注意：是 pos 内的下标，不是 pos+neg 合并后的
                owner_p.append(i)
                pos.append(text)
                pos_keys.append(base)
        for c in list(s["neg"])[:max_negatives]:
            for base, text in variants(c, doc_form, docs, ext_docs):
                if not text:
                    n_missing += 1
                    continue
                owner_n.append(i)
                neg.append(text)
                neg_keys.append(base)
        pos_mask_rows.append(mine)

    P, N = len(pos), len(neg)
    keys = pos_keys + neg_keys          # 列布局：正例在前、负例在后
    pos_mask = np.zeros((len(batch_samples), P), dtype=bool)
    for i, mine in enumerate(pos_mask_rows):
        for j in mine:
            pos_mask[i, j] = True
    forbid = np.zeros((len(batch_samples), P + N), dtype=bool)
    for i, s in enumerate(batch_samples):
        fb = s["forbid"]
        if fb:
            for j, c in enumerate(keys):
                if c in fb and not (j < P and pos_mask[i, j]):
                    forbid[i, j] = True
    return {
        "queries": queries, "pos": pos, "neg": neg,
        "pos_mask": pos_mask, "forbid": forbid,
        "keys": keys, "row_forbid": [s["forbid"] for s in batch_samples],
        "owner_p": owner_p, "owner_n": owner_n,
        "n_pos": P, "n_neg": N, "n_missing": n_missing,
        "n_forbid": int(forbid.sum()),
    }


def combine_masks(parts):
    """把 K 个 micro-batch 的候选拼成一次有效 batch：列 = 所有微批的正例+负例，
    行 = 所有微批的 query。这样跨 micro-batch 的样本才互为负例。"""
    import numpy as np

    P_total = sum(x["n_pos"] for x in parts)
    N_total = sum(x["n_neg"] for x in parts)
    B = sum(len(x["queries"]) for x in parts)
    pos_mask = np.zeros((B, P_total + N_total), dtype=bool)
    forbid = np.zeros((B, P_total + N_total), dtype=bool)
    pos_total = P_total
    # 列布局 = [所有 micro-batch 的正例][所有 micro-batch 的负例]，
    # 而每个 part 的 keys 是 [正例..., 负例...]，必须按列重排，否则掩码错位。
    keys = [k for x in parts for k in x["keys"][:x["n_pos"]]]
    keys += [k for x in parts for k in x["keys"][x["n_pos"]:]]
    row_forbid = [s for x in parts for s in x["row_forbid"]]
    r0 = p0 = n0 = 0
    for x in parts:
        b, P, N = len(x["queries"]), x["n_pos"], x["n_neg"]
        pos_mask[r0:r0 + b, p0:p0 + P] = x["pos_mask"]
        # 全行先按「禁止集」填，之后再把本行自己的正例放开
        fb = x["row_forbid"]
        for i in range(b):
            s = fb[i]
            if s:
                for j, c in enumerate(keys):
                    if c in s:
                        forbid[r0 + i, j] = True
        # 本行正例列永远允许（分子必须留在分母里）
        forbid[r0:r0 + b, p0:p0 + P][pos_mask[r0:r0 + b, p0:p0 + P]] = False
        r0 += b
        p0 += P
        n0 += N
    return pos_mask, forbid, pos_total


# ---------------------------------------------------------------------------
# 有效 batch 采样器（类不重复 + 排除集不冲突）
# ---------------------------------------------------------------------------
def iter_effective_batches(samples, eff_batch, rng):
    """按有效 batch 出样本；同一批内正例不重复副本类、排除集不相交。
    凑不满时从 defer 池继续找（实测拒绝率 ~7%）。"""
    order = list(range(len(samples)))
    rng.shuffle(order)
    defer = []
    batch, used_cls, used_excl = [], set(), set()
    scanned = rejects = 0
    i = 0
    while i < len(order) or defer:
        if i < len(order):
            idx = order[i]
            i += 1
        else:
            idx = defer.pop()
            scanned += 1
            if len(batch) + 1 <= eff_batch:
                batch.append(idx)          # 兜底：凑不满时放宽约束
                if len(batch) == eff_batch:
                    yield [samples[k] for k in batch]
                    batch, used_cls, used_excl = [], set(), set()
                continue
        s = samples[idx]
        scanned += 1
        if len(batch) < eff_batch and (s["classes"] & used_cls or s["excl"] & used_excl):
            rejects += 1
            defer.append(idx)
            continue
        batch.append(idx)
        used_cls |= s["classes"]
        used_excl |= s["excl"]
        if len(batch) == eff_batch:
            yield [samples[k] for k in batch]
            batch, used_cls, used_excl = [], set(), set()
    if batch:
        yield [samples[k] for k in batch]
    log(f"  采样器：扫描 {scanned} 次 / 拒绝 {rejects} 次"
        f"（拒绝率 {rejects / max(1, scanned) * 100:.1f}%）")


# ---------------------------------------------------------------------------
# gradient cache 训练步
# ---------------------------------------------------------------------------
def gradcache_step(tok, model, micro_parts, cfg):
    """两段式：① 无梯度前向拿叶子 embedding，逐块 backward 累积叶子梯度；
    ② 逐块重新前向并以保存的叶子梯度为上游梯度。数值上等于整个有效 batch 的对比损失。"""
    import torch

    pos_mask, forbid, _ = combine_masks(micro_parts)
    pm = torch.from_numpy(pos_mask).to("cuda")
    fb = torch.from_numpy(forbid).to("cuda")
    temp, dims = cfg["temperature"], cfg["mrl_dims"]
    log(f"  [dbg] parts={len(micro_parts)} "
        f"B={sum(len(x['queries']) for x in micro_parts)} "
        f"P={sum(len(x['pos']) for x in micro_parts)} "
        f"N={sum(len(x['neg']) for x in micro_parts)} "
        f"Σn_pos={sum(x['n_pos'] for x in micro_parts)} "
        f"Σn_neg={sum(x['n_neg'] for x in micro_parts)} "
        f"mask={tuple(pm.shape)}")

    leaves = []
    with torch.no_grad():
        for x in micro_parts:
            q = encode_query(tok, model, x["queries"], cfg).requires_grad_(True)
            p = encode(tok, model, x["pos"], cfg["max_length"]).requires_grad_(True)
            n = encode(tok, model, x["neg"], cfg["max_length"]).requires_grad_(True)
            leaves.append((q, p, n))

    Q = torch.cat([x[0] for x in leaves], 0)
    P = torch.cat([x[1] for x in leaves], 0)
    N = torch.cat([x[2] for x in leaves], 0)
    row = 0
    total = 0.0
    for x, (q, p, n) in zip(micro_parts, leaves):
        b = len(x["queries"])
        rows = slice(row, row + b)
        part = mrl_loss(Q, P, N, pm, fb, dims, temp)[rows].sum() / pm.shape[0]
        part.backward()
        total += float(part.detach())
        row += b

    for (q_l, p_l, n_l), x in zip(leaves, micro_parts):
        q = encode_query(tok, model, x["queries"], cfg)
        p = encode(tok, model, x["pos"], cfg["max_length"])
        n = encode(tok, model, x["neg"], cfg["max_length"])
        torch.autograd.backward([q, p, n], [q_l.grad, p_l.grad, n_l.grad])
    del Q, P, N, leaves, pm, fb
    return total


def plain_step(tok, model, micro_parts, cfg):
    """对照用：不做 gradient cache（每个 micro-batch 自己的分母）。--no-gradient-cache 时才走这里。"""
    import torch

    total = 0.0
    for x in micro_parts:
        q = encode_query(tok, model, x["queries"], cfg)
        p = encode(tok, model, x["pos"], cfg["max_length"])
        n = encode(tok, model, x["neg"], cfg["max_length"])
        pm = torch.from_numpy(x["pos_mask"]).to("cuda")
        fb = torch.from_numpy(x["forbid"]).to("cuda")
        loss = mrl_loss(q, p, n, pm, fb, cfg["mrl_dims"], cfg["temperature"]).mean()
        (loss / len(micro_parts)).backward()
        total += float(loss.detach()) / len(micro_parts)
    return total


# ---------------------------------------------------------------------------
# 优化器 / 断点 / 导出 / 评测
# ---------------------------------------------------------------------------
def build_optimizer(model, cfg, steps_per_epoch):
    import torch

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                            weight_decay=cfg["weight_decay"], betas=(0.9, 0.98), eps=1e-8)
    total_steps = max(1, steps_per_epoch * cfg["epochs"])
    warmup = max(1, int(total_steps * cfg["warmup_ratio"]))

    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda), total_steps, warmup


def save_checkpoint(out_dir: Path, model, opt, sched, epoch, step, cfg, batch_idx=0):
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    model_sd = model.state_dict()
    state = {
        "model": model_sd, "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(), "epoch": epoch, "step": step,
        "batch_idx": batch_idx, "config": cfg,
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_random_state": torch.get_rng_state(),
        "cuda_random_state": torch.cuda.get_rng_state_all(),
    }
    path = out_dir / f"step_{step:08d}.pt"
    torch.save(state, path)
    (out_dir / "latest.txt").write_text(str(path), encoding="utf-8")
    log(f"  存盘 {path.name}  ({path.stat().st_size/2**30:.2f} GB)")
    return path


def load_latest(out_dir: Path):
    import torch

    files = sorted(out_dir.glob("step_*.pt"))
    if not files:
        return None
    log(f"  续训 ← {files[-1].name}")
    return torch.load(files[-1], map_location="cpu", weights_only=False)


def load_state_compatible(model, sd: dict):
    return model.load_state_dict(sd, strict=False)


def export_model(model, tok, cfg, out_dir: Path, tag: str) -> Path:
    d = out_dir / tag
    d.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(d)
    tok.save_pretrained(d)
    # 这份 json 是**部署侧的推理契约**，要把含糊处写死：池化取哪个 token、
    # 归一化与 MRL 截断的先后、query/文档各自的模板。猜错一个就掉分。
    (d / "embedding_config.json").write_text(json.dumps({
        "base_model": cfg["model_path"],
        "init_checkpoint": cfg["init_checkpoint"],
        "embedding_dimension": 1024,
        "mrl_dimensions": cfg["mrl_dims"],

        "pooling": "last_token",
        "pooling_detail": "取注意力掩码里最后一个非 pad 位置（不是 [CLS]，不是均值）",
        "padding_side": "right",
        "truncation": True,
        "truncation_side": "right",
        "max_length": cfg["max_length"],

        "query_instruction_enabled": cfg["use_instruction"],
        "query_instruction": cfg["instruction"],
        "query_template": "Instruct: {instruction}\nQuery: {query}",
        "doc_prefix": "",

        "normalize": True,
        "normalize_after_mrl_truncate": True,
        "normalize_detail": "先按 mrl_dimensions 截断，再对截断后的向量做 L2 归一化",
        "similarity": "cosine",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"  导出 {d}")
    return d


def run_eval(model_dir: Path, sets: str, out_json: Path, cache_dir: Path, cfg: dict) -> bool:
    """Hook for an external evaluator. Pass one with --eval-script.

    The script receives --model/--sets/--out/--cache-dir/--attn and, when enabled,
    --instruction. It is skipped when --eval-script is empty.
    """
    script = cfg.get("eval_script") or ""
    if not script:
        log("  no --eval-script configured; skipping end-of-epoch evaluation")
        return False
    cmd = [sys.executable, script, "--backend", "hf",
           "--model", str(model_dir), "--sets", sets, "--out", str(out_json),
           "--cache-dir", str(cache_dir), "--attn", "sdpa"]
    # Training uses the instruction prefix, so evaluation must use the same one.
    if cfg.get("use_instruction"):
        cmd += ["--instruction", cfg["instruction"]]
    log("  评测：" + " ".join(cmd[-6:]))
    r = subprocess.run(cmd)
    if r.returncode != 0:
        log(f"  !! 评测退出码 {r.returncode}（继续训练，稍后可补跑）")
        return False
    return True


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------
def train(cfg, args):
    import torch

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "vector_cache"

    docs, _ = load_documents(cfg["doc_form"])
    ext_docs = load_external_docs()
    samples, dstat = load_samples(cfg["doc_form"], cfg["max_positives"],
                                  cfg["external_ratio"], cfg["seed"])
    log(f"samples {len(samples)} (internal {dstat['internal']} + external "
        f"{dstat['external']}, external share {dstat['external_share']:.1%}); "
        f"positives median {dstat['pos_median']} max {dstat['pos_max']}, "
        f"{dstat['pos_over_cap']} above cap ({cfg['max_positives']}, used as forbid only)")

    steps_per_epoch = math.ceil(len(samples) / (cfg["micro_batch_size"] *
                                               cfg["gradient_accumulation_steps"]))
    tok, model = load_model(cfg)
    opt, sched, total_steps, warmup = build_optimizer(model, cfg, steps_per_epoch)
    log(f"有效 batch {cfg['micro_batch_size']*cfg['gradient_accumulation_steps']} "
        f"= micro {cfg['micro_batch_size']} × accum {cfg['gradient_accumulation_steps']}；"
        f"{steps_per_epoch} 步/epoch，{total_steps} 步总计，warmup {warmup} 步")

    start_epoch = step = 0
    st = load_latest(out_dir)
    if st:
        load_state_compatible(model, st["model"])
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        start_epoch, step = int(st["epoch"]), int(st["step"])
        random.setstate(st["python_random_state"])
        np.random.set_state(st["numpy_random_state"])
        torch.set_rng_state(st["torch_random_state"])
        torch.cuda.set_rng_state_all(st["cuda_random_state"])
        del st

    rng = random.Random(cfg["seed"] + start_epoch)
    t0 = time.time()
    for epoch in range(start_epoch, cfg["epochs"]):
        log(f"=== epoch {epoch+1}/{cfg['epochs']} ===")
        nb = 0
        pending = []
        micro_in_step = 0
        loss_acc, loss_n = 0.0, 0
        loss_ema = None
        for samples_batch in iter_effective_batches(samples, cfg["micro_batch_size"] *
                                                    cfg["gradient_accumulation_steps"], rng):
            m = cfg["micro_batch_size"]
            for i in range(0, len(samples_batch), m):
                pending.append(assemble(samples_batch[i:i + m],
                                        cfg["positives_per_query"], cfg["doc_form"],
                                        docs, ext_docs, cfg["max_negatives"],
                                        rot=(epoch + cfg.get("rot_offset", 0))
                                            * cfg["positives_per_query"]))
            if len(pending) < cfg["gradient_accumulation_steps"]:
                if nb == 0:
                    continue          # 只有第一批可能不足
            opt.zero_grad(set_to_none=True)
            step_t0 = time.time()
            if cfg["use_gradient_cache"]:
                loss = gradcache_step(tok, model, pending, cfg)
            else:
                loss = plain_step(tok, model, pending, cfg)
            # 梯度范数是最直接的稳定性指标（loss 有批间噪声，grad norm 涨没涨更说明问题）
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            opt.step()
            sched.step()
            step += 1
            nb += 1
            loss_acc += loss
            loss_n += 1
            # 逐行 loss 的批间噪声很大，同时打一个 EMA 方便看趋势
            loss_ema = loss if loss_ema is None else 0.9 * loss_ema + 0.1 * loss
            if step % cfg["log_every_steps"] == 0 or nb == 1:
                log(f"  step {step}/{total_steps} loss={loss_acc/max(1,loss_n):.5f} "
                    f"ema={loss_ema:.4f} "
                    f"lr={opt.param_groups[0]['lr']:.3e} grad={gn:.3f} "
                    f"{time.time()-step_t0:.1f}s/step "
                    f"已用 {(time.time()-t0)/3600:.2f}h")
                loss_acc, loss_n = 0.0, 0
            pending = []
            if cfg["save_every_steps"] and step % cfg["save_every_steps"] == 0:
                save_checkpoint(out_dir / "ckpt", model, opt, sched, epoch, step, cfg, nb)
            if args.max_steps and step >= args.max_steps:
                log(f"到达 --max-steps {args.max_steps}，提前停")
                break
            if args.max_run_hours and (time.time() - t0) / 3600 >= args.max_run_hours:
                log("到达 --max-run-hours，停")
                break
        log(f"=== epoch {epoch+1} 结束（step {step}）===")
        save_checkpoint(out_dir / "ckpt", model, opt, sched, epoch + 1, step, cfg, 0)
        with torch.no_grad():
            d = export_model(model, tok, cfg, out_dir / "export", f"epoch{epoch+1}")
        if args.eval_sets:
            run_eval(d, args.eval_sets, out_dir / "eval" / f"epoch{epoch+1}.json",
                     cache_dir, cfg)
        if args.max_steps and step >= args.max_steps:
            break


# ---------------------------------------------------------------------------
# 无模型自检（本地 CPU 可跑）
# ---------------------------------------------------------------------------
def selfcheck(cfg):
    docs, _ = load_documents(cfg["doc_form"])
    ext_docs = load_external_docs()
    samples, dstat = load_samples(cfg["doc_form"], cfg["max_positives"],
                                  cfg["external_ratio"], cfg["seed"])
    m = cfg["micro_batch_size"]
    eff = m * cfg["gradient_accumulation_steps"]
    print(f"文档：内域 {len(docs)}（form={cfg['doc_form']}）外部池 {len(ext_docs)}")
    print(f"样本：{len(samples)} = 内域 {dstat['internal']} + 外部 {dstat['external']} "
          f"（外部占比 {dstat['external_share']:.1%}；外部按内域同比例 "
          f"{dstat['internal_train_frac']:.1%} 切）")
    print(f"正例：中位 {dstat['pos_median']} 最大 {dstat['pos_max']}，"
          f"超过上限 {cfg['max_positives']} 的 {dstat['pos_over_cap']} 条")

    rng = random.Random(cfg["seed"])
    batches, sizes, seqs = 0, [], []
    bad = {"no_pos": 0, "no_allowed": 0, "pos_forbidden": 0, "forbid_leak": 0, "twin_neg": 0}
    for sb in iter_effective_batches(samples, eff, rng):
        if batches >= 20:
            break
        batches += 1
        sizes.append(len(sb))
        parts = [assemble(sb[i:i + m], cfg["positives_per_query"], cfg["doc_form"],
                          docs, ext_docs, cfg["max_negatives"])
                 for i in range(0, len(sb), m)]
        for x in parts:
            seqs.append(len(x["queries"]) + x["n_pos"] + x["n_neg"])
            pm, fb, P = combine_masks([x])
            for i in range(pm.shape[0]):
                if not pm[i].any():
                    bad["no_pos"] += 1
                allowed = ~fb[i]
                if not allowed.any():
                    bad["no_allowed"] += 1
                if (pm[i] & fb[i]).any():
                    bad["pos_forbidden"] += 1
                # 禁止列里凡是本行 forbid 集合的 chunk，都不该是 allowed（正例除外）
                fb_set = x["row_forbid"][i]
                for j, c in enumerate(x["keys"]):
                    if c in fb_set and allowed[j] and not (j < P and pm[i, j]):
                        bad["forbid_leak"] += 1
                # dual：自己正例的另一种形态也不能被判为负例
                if cfg["doc_form"] == "dual":
                    own = {x["keys"][j] for j in range(P) if pm[i, j]}
                    for j, c in enumerate(x["keys"][P:]):
                        if c in own and allowed[P + j]:
                            bad["twin_neg"] += 1
    print(f"\n采样器：{batches} 个有效 batch，大小 {min(sizes)}~{max(sizes)}"
          f"（目标 {eff}）")
    print(f"微批序列数：中位 {statistics.median(seqs)} 最小 {min(seqs)} 最大 {max(seqs)}"
          f"（每 query = 1 + {cfg['positives_per_query']}×形态 + 负例形态）")
    # 把「正/负例各自展开成几个文档」摊开，免得 dual 到底有没有落到负例上看不出来
    rng2 = random.Random(cfg["seed"] + 7)
    probe = assemble(samples[:m], cfg["positives_per_query"], cfg["doc_form"],
                     docs, ext_docs, cfg["max_negatives"])
    n_int = sum(1 for s in samples[:m] if not s["ext"])
    n_ext = m - n_int
    print(f"展开实测（{m} 条样本：内域 {n_int} + 外部 {n_ext}）："
          f"正例列 {probe['n_pos']} 个、负例列 {probe['n_neg']} 个")
    print(f"  内域：1 条正例 chunk → {2 if cfg['doc_form'] == 'dual' else 1} 个文档，"
          f"1 条负例 chunk → {2 if cfg['doc_form'] == 'dual' else 1} 个（dual 下正负都双形态）")
    print("  外部：恒 raw（外部语料只有一种形态），"
          "正例 1 个/条、负例最多 max_negatives 个/条")
    print(f"掩码自检：{bad}")
    ok = (all(v == 0 for v in bad.values()) and bool(sizes)
          and sizes[0] == eff and all(s == eff for s in sizes[:-1]))
    print("自检" + ("通过 / SELFCHECK OK" if ok else "失败 / SELFCHECK FAILED"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description="Qwen3.5-0.8B 记忆检索 embedding 精调")
    ap.add_argument("--selfcheck", action="store_true", help="只跑数据/采样/掩码自检，不加载模型")
    ap.add_argument("--model", default=CONFIG["model_path"],
                    help="基座模型：本地目录或 HF hub id")
    ap.add_argument("--data-dir", default="data",
                    help="数据根目录（其下有 train/、external/、classes/）")
    ap.add_argument("--train-file", default=None, help="覆盖 <data-dir>/train/split_train.jsonl")
    ap.add_argument("--valid-file", default=None, help="覆盖 <data-dir>/train/split_valid.jsonl")
    ap.add_argument("--docs-file", default=None, help="覆盖 <data-dir>/train/documents_dual.jsonl")
    ap.add_argument("--external-dir", default=None, help="外部训练样本目录（可选）")
    ap.add_argument("--classes-dup", default=None, help="副本类文件（可选）")
    ap.add_argument("--classes-excl", default=None, help="兄弟边文件（可选）")
    ap.add_argument("--eval-script", default="",
                    help="可选的 epoch 末评测脚本；空 = 不评")
    ap.add_argument("--micro-batch", type=int, default=CONFIG["micro_batch_size"])
    ap.add_argument("--accum", type=int, default=CONFIG["gradient_accumulation_steps"])
    ap.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    ap.add_argument("--init-checkpoint", default=CONFIG["init_checkpoint"],
                    help="起始权重（.pt，含 {'model': state_dict}）。QAT 从上一轮精调的 epoch ckpt 起步，"
                         "例如 run_v2/ckpt/step_00000447.pt")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-run-hours", type=float, default=0)
    ap.add_argument("--lr", type=float, default=CONFIG["learning_rate"])
    ap.add_argument("--temperature", type=float, default=CONFIG["temperature"])
    ap.add_argument("--doc-form", default=CONFIG["doc_form"], choices=["raw", "clean", "dual"])
    ap.add_argument("--attn", default=CONFIG["attn"], choices=["eager", "sdpa", "flash_attention_2"])
    ap.add_argument("--grad-ckpt", default=CONFIG["grad_ckpt"],
                    choices=["reentrant", "nonreentrant", "none"])
    ap.add_argument("--positives-per-query", type=int, default=CONFIG["positives_per_query"])
    ap.add_argument("--rot-offset", type=int, default=CONFIG.get("rot_offset", 0),
                    help="正例轮转的起始偏移（单位=epoch）。分段续训时用它把覆盖接着往下走："
                         "上一段跑了 1 个 epoch（用了 [0,K)），这一段就 --rot-offset 1（用 [K,2K)）。"
                         "不改的话续训会从头覆盖同一批正例（覆盖率不增长）")
    ap.add_argument("--max-positives", type=int, default=CONFIG["max_positives"])
    ap.add_argument("--max-negatives", type=int, default=CONFIG["max_negatives"])
    ap.add_argument("--external-ratio", type=float, default=CONFIG["external_ratio"])
    ap.add_argument("--seed", type=int, default=CONFIG["seed"])
    ap.add_argument("--out-dir", default="run_v2")
    ap.add_argument("--eval-sets", default="locomo,locomo_zh,gatemem,valid",
                    help="epoch 末评测的集合（默认全部，要完整结果）；空串=不评")
    ap.add_argument("--no-gradient-cache", dest="gc", action="store_false", default=True)
    a = ap.parse_args()

    global DATA_TRAIN, DATA_VALID, DATA_DOCS_DUAL, DATA_EXTERNAL_TRAIN, \
        DATA_EXTERNAL_CORPORA, CLASSES_DUP, CLASSES_EXCL
    dd = a.data_dir.rstrip("/\\")
    DATA_TRAIN = a.train_file or f"{dd}/train/split_train.jsonl"
    DATA_VALID = a.valid_file or f"{dd}/train/split_valid.jsonl"
    DATA_DOCS_DUAL = a.docs_file or f"{dd}/train/documents_dual.jsonl"
    DATA_EXTERNAL_TRAIN = a.external_dir or f"{dd}/external/train"
    DATA_EXTERNAL_CORPORA = f"{dd}/external/corpora"
    CLASSES_DUP = a.classes_dup or f"{dd}/classes/dup_classes.tsv"
    CLASSES_EXCL = a.classes_excl or f"{dd}/classes/exclusion.jsonl"

    cfg = dict(CONFIG)
    for k, v in [("micro_batch_size", a.micro_batch), ("gradient_accumulation_steps", a.accum),
                 ("epochs", a.epochs), ("learning_rate", a.lr), ("temperature", a.temperature),
                 ("doc_form", a.doc_form), ("attn", a.attn), ("grad_ckpt", a.grad_ckpt),
                 ("positives_per_query", a.positives_per_query),
                 ("rot_offset", a.rot_offset),
                 ("max_positives", a.max_positives), ("max_negatives", a.max_negatives),
                 ("external_ratio", a.external_ratio), ("seed", a.seed),
                 ("use_gradient_cache", a.gc)]:
        cfg[k] = v
    cfg["model_path"] = a.model
    cfg["eval_script"] = a.eval_script
    cfg["init_checkpoint"] = a.init_checkpoint
    os.environ.setdefault("HF_HOME", str(ROOT / "hf_home"))

    if a.selfcheck:
        raise SystemExit(selfcheck(cfg))
    train(cfg, a)


# ---------------------------------------------------------------------------
# 损失（多正例 InfoNCE，按 MRL 维度逐档算）
# ---------------------------------------------------------------------------
def info_nce_dim(q, p, n, pos_mask, forbid, dim, temp):
    """-log( Σ_{p∈P} exp(s/T) / Σ_{d∈allowed} exp(s/T) )，masked_fill 到 -inf 实现。"""
    import torch
    import torch.nn.functional as F

    qd = F.normalize(q[:, :dim], p=2, dim=-1)
    pd = F.normalize(p[:, :dim], p=2, dim=-1)
    nd = F.normalize(n[:, :dim], p=2, dim=-1)
    pos_logits = qd @ pd.T
    all_logits = torch.cat([pos_logits, qd @ nd.T], dim=1)
    neg_inf = float("-inf")
    all_logits = all_logits.masked_fill(forbid, neg_inf)
    # pos_mask / forbid 都是 (B, P+N) 的整张掩码；pos_logits 只有 P 列，必须切。
    # （PyTorch masked_fill 的报错里 a/b 顺序是反的，别被它误导。）
    n_pos = pos_logits.size(1)
    pos_logits = pos_logits.masked_fill(~pos_mask[:, :n_pos], neg_inf)
    return -(torch.logsumexp(pos_logits / temp, dim=1)
             - torch.logsumexp(all_logits / temp, dim=1))


def mrl_loss(q, p, n, pos_mask, forbid, dims, temp):
    import torch
    losses = [info_nce_dim(q, p, n, pos_mask, forbid, d, temp) for d in dims]
    # 每个 info_nce_dim 返回 (B,) 的逐 query 损失；对 MRL 维度取平均后仍是 (B,)，
    # 调用方要按 micro-batch 切片（gradcache_step），所以不能在这里 mean 成标量。
    return torch.stack(losses).mean(dim=0)


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------
def load_model(cfg):
    import torch
    from transformers import AutoModel, AutoTokenizer

    local = p(cfg["model_path"])
    local_only = local.exists()
    path = str(local) if local_only else cfg["model_path"]
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True,
                                        local_files_only=local_only)
    tok.padding_side = "right"        # 右 padding 下 last_token_pool 才取到真实结尾
    try:
        model = AutoModel.from_pretrained(path, dtype=torch.bfloat16,
                                          attn_implementation=cfg["attn"],
                                          trust_remote_code=True, local_files_only=local_only)
    except (TypeError, ValueError):
        model = AutoModel.from_pretrained(path, torch_dtype=torch.bfloat16,
                                          trust_remote_code=True, local_files_only=local_only)
        model.config._attn_implementation = cfg["attn"]
    full = model
    if hasattr(model, "language_model") and not hasattr(model, "embed_tokens"):
        model = model.language_model
        del full
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if cfg["grad_ckpt"] != "none" and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": cfg["grad_ckpt"] == "reentrant"})
    model = model.to("cuda")
    model.train()
    n_on = sum(1 for m in model.modules() if getattr(m, "gradient_checkpointing", False))
    log(f"模型 {cfg['model_path']} | attn={cfg['attn']} | 梯度检查点 "
        f"is_gradient_checkpointing={getattr(model, 'is_gradient_checkpointing', None)} "
        f"开启模块数={n_on} | 参数 {sum(x.numel() for x in model.parameters())/1e6:.1f}M")
    if not getattr(model, "is_gradient_checkpointing", False):
        raise SystemExit("梯度检查点没生效——长序列会 OOM，先解决再跑")

    init = cfg.get("init_checkpoint")
    if init:
        ck = Path(init)
        if not ck.is_absolute():
            ck = p(init)
        if not ck.exists():
            raise SystemExit(f"找不到 init_checkpoint: {ck}")
        import torch as _t
        state = _t.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        log(f"初始化权重 ← {ck.name} (step {state.get('step')})")
        del state
        gc.collect()
    return tok, model


def encode(tok, model, texts, max_length):
    import torch
    import torch.nn.functional as F

    enc = tok(texts, padding=True, truncation=True, max_length=max_length,
              return_tensors="pt")
    enc = {k: v.to("cuda") for k, v in enc.items()}
    out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                use_cache=False, return_dict=True)
    mask = enc["attention_mask"]
    idx = mask.sum(dim=1).sub(1).clamp(min=0)
    pooled = out.last_hidden_state[torch.arange(mask.size(0), device=mask.device), idx]
    return pooled[:, :1024]


def encode_query(tok, model, texts, cfg):
    if cfg["use_instruction"]:
        texts = [f"Instruct: {cfg['instruction']}\nQuery: {t}" for t in texts]
    return encode(tok, model, texts, cfg["max_length"])


if __name__ == "__main__":
    main()
