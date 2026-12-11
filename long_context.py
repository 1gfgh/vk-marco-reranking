import numpy as np
import torch

from encoders import _passages


BATCH_SIZE = 16
MAX_LENGTH = 256


def score_prefix256(corpus, queries, pairs, tokenizer, model):
    query_ids = pairs['query_id'].to_numpy()
    query_tokens = {}
    for query_id in pairs['query_id'].unique():
        query_tokens[query_id] = tokenizer.encode(queries[query_id], add_special_tokens=False)
    documents = {}
    for row, document_id in enumerate(pairs['document_id']):
        documents.setdefault(str(document_id).encode(), []).append(row)
    scores = np.full(len(pairs), np.nan, dtype=np.float32)
    with torch.inference_mode():
        for texts, groups in _passages(corpus, documents, BATCH_SIZE, MAX_LENGTH, count_pairs=True):
            encoded = []
            positions = []
            for text, rows in zip(texts, groups):
                passage = tokenizer.encode(text, add_special_tokens=False, verbose=False)
                for row in rows:
                    encoded.append(tokenizer.prepare_for_model(
                        query_tokens[query_ids[row]], passage, truncation=True, max_length=MAX_LENGTH,
                        return_token_type_ids=False, verbose=False,
                    ))
                    positions.append(row)
            order = sorted(range(len(encoded)), key=lambda index: len(encoded[index]['input_ids']))
            for start in range(0, len(order), BATCH_SIZE):
                batch = order[start:start + BATCH_SIZE]
                tokens = tokenizer.pad(list(map(encoded.__getitem__, batch)), return_tensors='pt').to(model.device)
                rows = list(map(positions.__getitem__, batch))
                scores[rows] = model(**tokens).logits.flatten().float().cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError('Missing BGE score')
    return scores
