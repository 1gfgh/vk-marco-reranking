import logging
import math
import re
from collections import Counter
from heapq import heapify, heapreplace
from pathlib import Path

import numpy as np
import pandas as pd


WORD_PATTERN = re.compile(r'\w+')
LOGGER = logging.getLogger(__name__)
K1 = 2.0
B_TITLE = 1.0
B_BODY = 0.75
TITLE_WEIGHT = 10.0
ID_COLUMNS = ('query_id', 'document_id')
SCORE_COLUMNS = ('bm25_title', 'bm25_body')
TEXT_COLUMNS = (
    'title_length', 'body_length', 'proximity_title', 'proximity_body', 'phrase_title', 'phrase_body',
)
FEATURE_COLUMNS = ('bm25f',) + SCORE_COLUMNS + TEXT_COLUMNS


def tokenize(text):
    return WORD_PATTERN.findall(text.lower().replace('ё', 'е'))


def _token_positions(tokens, terms):
    positions = {}
    for term in terms:
        positions[term] = []
    if not positions:
        return positions
    for offset, token in enumerate(tokens):
        occurrences = positions.get(token)
        if occurrences is not None:
            occurrences.append(offset)
    return positions


def _proximity(positions):
    term_count = len(positions)
    if term_count < 2 or not all(positions):
        return 0.0

    starts = []
    last = 0
    for term_index, occurrences in enumerate(positions):
        start = occurrences[0]
        starts.append((start, term_index, 0))
        last = max(last, start)
    heapify(starts)
    shortest = last - starts[0][0] + 1
    while shortest > term_count:
        _, term_index, offset = starts[0]
        next_offset = offset + 1
        if next_offset == len(positions[term_index]):
            break
        start = positions[term_index][next_offset]
        heapreplace(starts, (start, term_index, next_offset))
        last = max(last, start)
        shortest = min(shortest, last - starts[0][0] + 1)
    return term_count / shortest


def _has_phrase(tokens, query, positions):
    if len(query) < 2 or len(query) > len(tokens):
        return False

    fewest_occurrences = None
    query_offset = 0
    for offset, term in enumerate(query):
        occurrences = positions.get(term)
        if not occurrences:
            return False
        if fewest_occurrences is None or len(occurrences) < len(fewest_occurrences):
            fewest_occurrences = occurrences
            query_offset = offset

    for occurrence in fewest_occurrences:
        start = occurrence - query_offset
        if start >= 0 and tokens[start:start + len(query)] == query:
            return True
    return False


def _read_corpus(corpus_path, queries, query_ids, rows_by_document, offsets, candidate_corpus):
    query_terms = set()
    for _, terms in queries.values():
        query_terms.update(terms)

    all_df = Counter()
    title_df = Counter()
    body_df = Counter()
    document_count = 0
    total_title_length = 0
    total_body_length = 0
    term_counts = np.empty((offsets[-1], 2), dtype=np.int32)
    text_features = np.empty((len(query_ids), len(TEXT_COLUMNS)), dtype=np.float32)

    with Path(corpus_path).open('rb') as corpus:
        for line in corpus:
            fields = line.rstrip(b'\r\n').split(b'\t', 3)
            fields.extend([b''] * (4 - len(fields)))
            document_id, _, title, body = fields
            if not document_id:
                raise ValueError(f'Empty document ID at corpus line {document_count + 1}')

            title_tokens = tokenize(title.decode('utf-8'))
            body_tokens = tokenize(body.decode('utf-8'))
            title_terms = query_terms.intersection(title_tokens)
            body_terms = query_terms.intersection(body_tokens)
            title_df.update(title_terms)
            body_df.update(body_terms)
            all_df.update(title_terms | body_terms)
            document_count += 1
            total_title_length += len(title_tokens)
            total_body_length += len(body_tokens)
            if document_count % 100000 == 0:
                LOGGER.info('Read %d corpus documents', document_count)

            rows = rows_by_document.get(document_id)
            if rows is None:
                continue
            if not rows:
                raise ValueError(f'Duplicate candidate document {document_id.decode("utf-8")!r} in corpus')
            rows_by_document[document_id] = ()
            if candidate_corpus is not None:
                candidate_corpus.write(line)

            needed_terms = set()
            for row in rows:
                needed_terms.update(queries[query_ids[row]][1])
            title_positions = _token_positions(title_tokens, title_terms & needed_terms)
            body_positions = _token_positions(body_tokens, body_terms & needed_terms)

            for row in rows:
                query, terms = queries[query_ids[row]]
                title_matches = []
                body_matches = []
                for term_offset, term in enumerate(terms, start=offsets[row]):
                    title_occurrences = title_positions.get(term, ())
                    body_occurrences = body_positions.get(term, ())
                    title_matches.append(title_occurrences)
                    body_matches.append(body_occurrences)
                    term_counts[term_offset] = len(title_occurrences), len(body_occurrences)

                text_features[row] = (
                    len(title_tokens), len(body_tokens),
                    _proximity(title_matches), _proximity(body_matches),
                    _has_phrase(title_tokens, query, title_positions),
                    _has_phrase(body_tokens, query, body_positions),
                )

    if not document_count:
        raise ValueError('The document corpus is empty')
    for document_id, rows in rows_by_document.items():
        if rows:
            raise ValueError(f'Candidate document {document_id.decode("utf-8")!r} is missing from corpus')

    idf = {}
    for term in query_terms:
        values = []
        for field_df in (all_df, title_df, body_df):
            frequency = field_df[term]
            values.append(math.log1p((document_count - frequency + 0.5) / (frequency + 0.5)))
        idf[term] = values
    average_lengths = total_title_length / document_count, total_body_length / document_count
    return term_counts, text_features, idf, average_lengths


def _field_scale(lengths, average, b, weight):
    scales = np.zeros(len(lengths), dtype=np.float64)
    if average:
        lengths = lengths.astype(np.float64)
        factors = 1 - b + b * lengths / average
        np.divide(weight, factors, out=scales, where=lengths > 0)
    return scales[:, None]


def _bm25(frequency, idf):
    contributions = idf * frequency * (K1 + 1) / (frequency + K1)
    return np.cumsum(contributions, axis=1)[:, -1]


def _score_queries(queries, rows_by_query, offsets, counts, lengths, idf, averages):
    bm25f = np.zeros(len(lengths), dtype=np.float64)
    scores = np.zeros((len(lengths), len(SCORE_COLUMNS)), dtype=np.float32)
    for query_id, rows in rows_by_query.items():
        _, terms = queries[query_id]
        if not terms:
            continue

        term_offsets = offsets[rows, None] + np.arange(len(terms))
        title_counts = counts[term_offsets, 0]
        body_counts = counts[term_offsets, 1]
        title_lengths = lengths[rows, 0]
        body_lengths = lengths[rows, 1]
        all_idf, title_idf, body_idf = np.asarray(list(map(idf.__getitem__, terms))).T

        weighted_title = title_counts * _field_scale(title_lengths, averages[0], B_TITLE, TITLE_WEIGHT)
        normalized_title = title_counts * _field_scale(title_lengths, averages[0], B_TITLE, 1.0)
        normalized_body = body_counts * _field_scale(body_lengths, averages[1], B_BODY, 1.0)
        bm25f[rows] = _bm25(weighted_title + normalized_body, all_idf)

        scores[rows] = np.column_stack((
            _bm25(normalized_title, title_idf),
            _bm25(normalized_body, body_idf),
        ))
    return bm25f, scores


def build_features(corpus_path, queries, pairs, candidate_corpus=None):
    ids = pairs.loc[:, list(ID_COLUMNS)]
    if ids.isna().any().any():
        raise ValueError('Pair IDs must be present')

    query_texts = {}
    for query_id, query in queries.items():
        query_texts[str(query_id)] = query

    query_ids = []
    rows_by_query = {}
    rows_by_document = {}
    tokenized_queries = {}
    offsets = np.zeros(len(ids) + 1, dtype=np.int64)
    for row, (query_id, document_id) in enumerate(ids.itertuples(index=False, name=None)):
        query_id = str(query_id)
        document_id = str(document_id).encode('utf-8')
        if query_id not in tokenized_queries:
            if query_id not in query_texts:
                raise ValueError(f'Missing text for query {query_id!r}')
            query = tokenize(query_texts[query_id])
            tokenized_queries[query_id] = query, sorted(set(query))
        query_ids.append(query_id)
        rows_by_query.setdefault(query_id, []).append(row)
        rows_by_document.setdefault(document_id, []).append(row)
        offsets[row + 1] = offsets[row] + len(tokenized_queries[query_id][1])

    if ids.empty:
        bm25f = np.empty(0, dtype=np.float64)
        scores = np.empty((0, len(SCORE_COLUMNS)), dtype=np.float32)
        text_features = np.empty((0, len(TEXT_COLUMNS)), dtype=np.float32)
    else:
        counts, text_features, idf, averages = _read_corpus(
            corpus_path, tokenized_queries, query_ids, rows_by_document, offsets, candidate_corpus,
        )
        rows_by_document.clear()
        query_ids.clear()
        bm25f, scores = _score_queries(
            tokenized_queries, rows_by_query, offsets, counts, text_features[:, :2], idf, averages
        )

    result = pd.DataFrame(scores, columns=SCORE_COLUMNS, index=ids.index)
    result.insert(0, 'bm25f', bm25f)
    text = pd.DataFrame(text_features, columns=TEXT_COLUMNS, index=ids.index)
    return pd.concat((ids, result, text), axis=1)
