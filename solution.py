#!/usr/bin/env python3

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from transformers import logging as transformer_logging

from encoders import load_bge, score_bge
from features import FEATURE_COLUMNS, ID_COLUMNS, build_features
from long_context import score_prefix256


ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'weights'
LOGGER = logging.getLogger(__name__)
TOP_K = 12


def read_queries(path):
    queries = {}
    with path.open(encoding='utf-8') as file:
        for line in file:
            query_id, text = line.rstrip('\r\n').split('\t', 1)
            query_id = int(query_id)
            if query_id in queries:
                raise ValueError(f'Duplicate query {query_id}')
            queries[query_id] = text.strip()
    return queries


def places(pairs, scores):
    if scores.shape != (len(pairs),) or not np.isfinite(scores).all():
        raise ValueError('Expected one finite score per document')
    ranked = pairs.assign(score=scores).sort_values(
        ['query_id', 'score', 'document_id'], ascending=[True, False, True],
    )
    ranks = ranked.groupby('query_id', sort=False).cumcount(ascending=False) + 1
    return ranks.reindex(pairs.index).to_numpy(copy=True)


def predict_tree(frame, directory):
    values = frame.loc[:, list(FEATURE_COLUMNS) + ['bge']].to_records(index=False)
    np.save(directory / 'features.npy', values, allow_pickle=False)
    subprocess.run([sys.executable, ROOT / 'predict_tree.py', WEIGHTS / 'ranker.txt', directory], check=True)
    return np.load(directory / 'scores.npy', allow_pickle=False)


def rank_documents(directory, objects, device):
    pairs = objects.rename(columns={'QueryId': 'query_id', 'DocumentId': 'document_id'})
    pairs = pairs.loc[:, list(ID_COLUMNS)]
    if pairs.empty:
        return np.empty(0, dtype=np.int64)
    queries = read_queries(directory / 'vkmarco-doceval-queries.tsv')
    with TemporaryDirectory() as temporary:
        work = Path(temporary)
        candidate_corpus = work / 'candidates.tsv'
        LOGGER.info('Calculating BM25 and positional features')
        with candidate_corpus.open('wb') as target:
            frame = build_features(directory / 'vkmarco-docs.tsv', queries, pairs, target)
        LOGGER.info('Scoring all candidates with BGE64')
        tokenizer, model = load_bge(WEIGHTS / 'bge', device)
        frame['bge'] = score_bge(candidate_corpus, queries, pairs, tokenizer, model).astype(np.float64)
        LOGGER.info('Scoring candidates with LambdaMART')
        scores = predict_tree(frame, work)
        ranks = places(pairs, scores)
        sizes = pairs.groupby('query_id', sort=False)['document_id'].transform('size').to_numpy()
        offset = np.maximum(sizes - TOP_K, 0)
        head = ranks > offset
        selected = pairs.loc[head]
        LOGGER.info('Scoring %d shortlisted candidates with BGE256', len(selected))
        scores = score_prefix256(candidate_corpus, queries, selected, tokenizer, model)
        ranks[head] = offset[head] + places(selected, scores)
    return ranks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('--submission_file', type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    transformer_logging.set_verbosity_error()
    torch.set_num_threads(1)
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    device = 'cpu'
    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    objects = pd.read_csv(args.data_dir / 'objects.csv', dtype={'DocumentId': str})
    if objects[['ObjectId', 'QueryId', 'DocumentId']].isna().any().any():
        raise ValueError('Missing candidate ID')
    if not objects['ObjectId'].is_unique or objects.duplicated(['QueryId', 'DocumentId']).any():
        raise ValueError('Repeated object or candidate pair')
    LOGGER.info('Scoring %d candidates on %s', len(objects), device)
    scores = rank_documents(args.data_dir, objects, device)
    objects[['ObjectId']].assign(Score=scores).to_csv(args.submission_file, index=False)


if __name__ == '__main__':
    main()
