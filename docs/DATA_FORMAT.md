# Data format

All files are UTF-8 JSONL unless noted. Paths below are relative to `--data-dir`
(default `data`); every path can also be overridden individually with `--train-file`,
`--valid-file`, `--docs-file`, `--external-dir`, `--classes-dup`, `--classes-excl`.

Only two things are strictly required: the document table and the training file.
Everything else degrades gracefully (with a warning) or is optional.

---

## 1. Documents — `train/documents_dual.jsonl`

One line **per form per chunk**. With `--doc-form dual` each chunk needs both forms;
with `raw` or `clean` only the requested form is read.

```json
{"chunk_id": "mem:00123", "form": "raw",   "text": "# Light Sleep\nstatus: ok\nuser: ..."}
{"chunk_id": "mem:00123", "form": "clean", "text": "Deployment uses port 8080 and ..."}
```

| field | type | notes |
| --- | --- | --- |
| `chunk_id` | string | must match the ids used in `positives` / `negative` / `neg_mask` |
| `form` | `"raw"` \| `"clean"` | |
| `text` | string | non-empty; empty text is treated as missing |

**What "clean" means is up to you**, but it must be deterministic and derived from the raw
text by the same normaliser that produced the index — otherwise the two forms drift apart.
In our corpus `clean` removes machine-generated bookmark lines, normalises Unicode (NFC),
and strips greetings while leaving `user:` / `assistant:` markers intact.

The `raw` and `clean` forms of the same `chunk_id` are never negatives of each other.

## 2. Training samples — `train/split_train.jsonl`

```json
{
  "pair_id": "q00042",
  "query": "deployment port default",
  "positives": ["mem:00123", "mem:00456", "mem:00789"],
  "negative": "mem:00999",
  "neg_mask": ["mem:00999", "mem:01000"],
  "tier": "detail"
}
```

| field | required | notes |
| --- | --- | --- |
| `query` | yes | raw query text; the instruction prefix is added by the trainer |
| `positives` | yes | non-empty list of `chunk_id`s. More than `--max-positives` (default 8) are kept only as forbid-only entries, not sampled as positives. |
| `negative` | no | a single explicit negative (the trainer's `--max-negatives` also applies to it) |
| `neg_mask` | no | chunk ids that must never appear in the denominator for this query |
| `pair_id` | no | stable id; used in logs only |
| `tier` | no | free-form tag, carried through to stats |

Per step the trainer samples `--positives-per-query` (default 2) positives **by rotation**
(epoch `e` starts at index `e*K`), not randomly, so long positive lists get full coverage.

## 3. Validation samples — `train/split_valid.jsonl`

Same schema as the training file. The trainer does **not** use the text; it only counts the
lines to compute the train/valid fraction, which is then applied to the external pool.
It is safe to point it at an empty file, but a real holdout is what you want.

## 4. External training data (optional)

`external/train/*_train.jsonl`:

```json
{"id": "ext-q1", "query": "...", "positives": ["ext:d1"], "negatives": ["ext:d2"], "source": "lme"}
```

`external/corpora/*_documents.jsonl`:

```json
{"doc_id": "ext:d1", "text": "..."}
```

External documents are always treated as `raw` (there is no clean twin). Both the train
file and the corpora are optional; if the train dir is absent the loader simply returns no
external samples. `--external-ratio` controls the share of external samples in the mixed
training set; the pool is first subsampled with the same train fraction as the internal set.

## 5. Near-duplicate files (optional, strongly recommended)

These files let the forbid set cover near-duplicates of **every** positive, not just the one
the `neg_mask` was built for. Without them, near-duplicate chunks that land in the same
batch are silently treated as negatives.

`classes/dup_classes.tsv` — header line, then `chunk_id <TAB> duplicate_class_id`:

```text
chunk_id	class_id
mem:00123	c0001
mem:00456	c0001
```

`classes/exclusion.jsonl`:

```json
{"chunk_id": "mem:00123", "brother_ids": ["mem:00456", "mem:00789"]}
```

Sibling edges are the sliding-window / same-line-range neighbours produced by your chunker.
A chunk's own positive entries are always allowed even if they appear in these files.

## 6. How the masks are built

For each sample:

```text
forbid = positives
       ∪ neg_mask
       ∪ { duplicate-class members of every positive }
       ∪ { sibling edges of every positive }
```

The loss computes

```text
-log( Σ_{p ∈ chosen positives} exp(s(q,p)/T)
      / Σ_{d ∈ batch, d ∉ forbid} exp(s(q,d)/T) )
```

and the sampler additionally refuses to put two samples with the same duplicate class, or
overlapping exclusion sets, into one effective batch.

## 7. Toy example

```bash
python examples/make_toy_data.py --out data
python train_finetune.py --selfcheck
```

This writes ~240 synthetic chunks, 1,400 train samples and 120 external samples into the
layout above. It intentionally omits `classes/` so the optional path is exercised too.
