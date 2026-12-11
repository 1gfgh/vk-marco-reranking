from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def _passages(corpus, documents, batch_size, length, count_pairs=False):
    passages = []
    groups = []
    count = 0
    with Path(corpus).open('rb') as file:
        for line in file:
            end = line.find(b'\t')
            document_id = line[:end]
            if end < 0:
                document_id = line.rstrip(b'\r\n')
            rows = documents.pop(document_id, None)
            if rows is None:
                continue
            fields = line.rstrip(b'\r\n').split(b'\t', 3)
            fields.extend([b''] * (4 - len(fields)))
            title = fields[2].decode('utf-8').strip()
            body = fields[3].lstrip()[:16 * length].decode('utf-8', errors='ignore').strip()
            text = title or body
            if title and body:
                text = f'{title}. {body}'
            passages.append(text)
            groups.append(rows)
            if count_pairs:
                count += len(rows)
            else:
                count += 1
            if count >= 4 * batch_size:
                yield passages, groups
                passages = []
                groups = []
                count = 0
            if not documents:
                break
    if documents:
        raise ValueError(f'Missing candidate document {next(iter(documents))!r}')
    if passages:
        yield passages, groups


def load_bge(directory, device):
    precision = torch.float32
    if device != 'cpu':
        precision = torch.float16
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        directory, local_files_only=True, use_safetensors=True,
        dtype=precision, attn_implementation='sdpa',
    ).to(device).eval()
    return tokenizer, model


def score_bge(corpus, queries, pairs, tokenizer, model):
    batch_size = 32
    texts = pairs['query_id'].map(queries)
    if texts.isna().any():
        raise ValueError('Missing query text')
    texts = texts.tolist()
    documents = {}
    for row, document_id in enumerate(pairs['document_id']):
        documents.setdefault(document_id.encode(), []).append(row)
    scores = np.full(len(pairs), np.nan, dtype=np.float32)
    with torch.inference_mode():
        for passages, groups in _passages(corpus, documents, batch_size, 64):
            batch_rows = []
            batch_texts = []
            for passage, rows in zip(passages, groups):
                for row in rows:
                    batch_rows.append(row)
                    batch_texts.append(passage)
            order = sorted(
                range(len(batch_rows)),
                key=lambda index: len(texts[batch_rows[index]]) + len(batch_texts[index]),
            )
            for start in range(0, len(order), batch_size):
                batch = order[start:start + batch_size]
                rows = list(map(batch_rows.__getitem__, batch))
                tokens = tokenizer(
                    list(map(texts.__getitem__, rows)), list(map(batch_texts.__getitem__, batch)),
                    padding=True, truncation=True, max_length=64, return_tensors='pt',
                ).to(model.device)
                scores[rows] = model(**tokens).logits.flatten().float().cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError('Missing BGE score')
    return scores
