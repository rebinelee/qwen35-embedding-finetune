#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate a tiny synthetic dataset in the layout expected by train_finetune.py.

It is deliberately fake and tiny: the goal is to exercise the data loader, batch
sampler and mask logic (`--selfcheck`) without shipping any real corpus.

Layout written under <out>/ (default: ./data):

    train/documents_dual.jsonl   {chunk_id, form: raw|clean, text}   (2 lines per chunk)
    train/split_train.jsonl      {pair_id, query, positives, negative, neg_mask, tier}
    train/split_valid.jsonl      same shape, used only to compute the train fraction
    external/train/toy_train.jsonl
    external/corpora/toy_documents.jsonl

No classes/ files are written on purpose, so the loader's optional path is exercised
too (a warning is expected in --selfcheck).

Usage
    python examples/make_toy_data.py            # writes ./data
    python examples/make_toy_data.py --out /tmp/toy --n-train 2000
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TOPICS = [
    "deployment", "billing", "authentication", "scheduling", "storage",
    "networking", "monitoring", "backup", "permissions", "notifications",
]
ASPECTS = ["setup", "limits", "failure modes", "migration", "defaults", "retention"]


def clean_text(topic: str, aspect: str, i: int) -> str:
    return (f"The {topic} {aspect} policy for component {i} is documented here. "
            f"It lists the supported values, the recommended sequence of steps, "
            f"and the known constraints for the {topic} path.")


def raw_text(clean: str, i: int) -> str:
    # Same content plus the kind of noise real agent transcripts carry.
    return (f"# Light Sleep\nstatus: ok\nconfidence: 0.9\n"
            f"user: so what did we decide about item {i}?\n"
            f"assistant: {clean}\n"
            f"evidence: chunk-{i:05d}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data"))
    ap.add_argument("--n-docs", type=int, default=240)
    ap.add_argument("--n-train", type=int, default=1400)
    ap.add_argument("--n-valid", type=int, default=200)
    ap.add_argument("--n-external", type=int, default=120)
    ap.add_argument("--positives", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    out = Path(a.out)
    for sub in ("train", "external/train", "external/corpora"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    docs = []
    for i in range(a.n_docs):
        topic = TOPICS[i % len(TOPICS)]
        aspect = ASPECTS[(i // len(TOPICS)) % len(ASPECTS)]
        ck = f"toy:{i:05d}"
        c = clean_text(topic, aspect, i)
        docs.append(ck)
        with open(out / "train/documents_dual.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"chunk_id": ck, "form": "raw",
                                "text": raw_text(c, i)}, ensure_ascii=False) + "\n")
            f.write(json.dumps({"chunk_id": ck, "form": "clean",
                                "text": c}, ensure_ascii=False) + "\n")

    def sample(prefix: str, n: int, tier: str):
        rows = []
        for j in range(n):
            topic = TOPICS[j % len(TOPICS)]
            aspect = ASPECTS[(j // len(TOPICS)) % len(ASPECTS)]
            # Pick positives from the same topic/aspect bucket, then one other chunk.
            same = [d for d in docs
                    if TOPICS[int(d.split(":")[1]) % len(TOPICS)] == topic]
            pos = rng.sample(same, min(a.positives, len(same)))
            neg = rng.choice([d for d in docs if d not in pos])
            rows.append({
                "pair_id": f"{prefix}{j:05d}",
                "query": f"{topic} {aspect}",
                "positives": pos,
                "negative": neg,
                "neg_mask": [neg],
                "tier": tier,
            })
        return rows

    for name, n, tier in (("split_train.jsonl", a.n_train, "train"),
                          ("split_valid.jsonl", a.n_valid, "valid")):
        with open(out / "train" / name, "w", encoding="utf-8") as f:
            for o in sample("r", n, tier):
                f.write(json.dumps(o, ensure_ascii=False) + "\n")

    ext_ids = [f"toyext:{i:05d}" for i in range(a.n_external)]
    with open(out / "external/corpora/toy_documents.jsonl", "w", encoding="utf-8") as f:
        for i, did in enumerate(ext_ids):
            f.write(json.dumps({"doc_id": did,
                                "text": clean_text("external", "usage", i)},
                               ensure_ascii=False) + "\n")
    with open(out / "external/train/toy_train.jsonl", "w", encoding="utf-8") as f:
        for i in range(a.n_external):
            pos = [ext_ids[i % len(ext_ids)]]
            neg = [ext_ids[(i + 1) % len(ext_ids)]]
            f.write(json.dumps({
                "id": f"toyext-q{i:05d}",
                "query": "external usage",
                "positives": pos,
                "negatives": neg,
                "source": "toy",
            }, ensure_ascii=False) + "\n")

    print(f"wrote toy dataset to {out}")
    print(f"  docs {a.n_docs} | train {a.n_train} | valid {a.n_valid} | external {a.n_external}")
    print("next: python train_finetune.py --selfcheck")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
