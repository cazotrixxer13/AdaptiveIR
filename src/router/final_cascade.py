import argparse
import csv
import time
from dataclasses import dataclass

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from router.data import METHODS, RouterData, load_router_data
from router.final_features import CorpusTerms, QueryProjection, direct_features, bm25_features, hybrid_features, features
from router.final_models import B, P, D, H, R, CONFIGS, fit_models, predict
from utils import DATASETS, DATA_DIRECTORY, PROJECT_ROOT, TOP_K, load_corpus, load_json, read_jsonl, save_json

SEED = 6
MEMBERS = 2
MAX_EPOCHS = 250
FIQA_SHARE = .75
MODEL = PROJECT_ROOT / 'models' / 'query_router_final_three'
OUT = DATA_DIRECTORY / 'router_results' / 'final_three'
PROFILES = ('efficient', 'balanced', 'quality')

POLICIES = {
    'efficient': {
        'fiqa': {'kind': 'fixed', 'mode': 'direct', 'name': 'hybrid'},
        'scifact': {'kind': 'gain', 'mode': 'bm25_probe', 'name': 'ridge',
                    'price': .008, 'margin': -.015, 'retain': True}
    },
    'balanced': {
        'fiqa': {'kind': 'gain', 'mode': 'hybrid_probe', 'name': 'nn_wide_gain',
                 'price': .00035, 'margin': .05, 'retain': False},
        'scifact': {'kind': 'gain', 'mode': 'hybrid_probe', 'name': 'nn_ensemble',
                    'price': .00045, 'margin': .0075, 'retain': False}
    },
    'quality': {
        'fiqa': {'kind': 'gain', 'mode': 'hybrid_probe', 'name': 'nn_pairwise',
                 'price': 0., 'margin': .05, 'ce_bias': 0., 'allowed': 'all'},
        'scifact': {'kind': 'gain', 'mode': 'hybrid_probe', 'name': 'blend',
                    'price': 0., 'margin': 0., 'ce_bias': 0., 'allowed': 'all'}
    }
}
MODES = ('bm25_probe', 'hybrid_probe')


@dataclass
class Prepared:
    data: RouterData
    domains: np.ndarray
    features: dict
    elapsed: dict


def indexes():
    return {ds: CorpusTerms(dict(zip(*load_corpus(ds)))) for ds in DATASETS}


def prepare(split, corpus):
    print(f'Preparing {split}: original retrieval outcomes only', flush=True)
    data = load_router_data(split)
    records = {}
    for ds in DATASETS:
        for method in ('bm25', 'dense_finetuned', 'hybrid'):
            path = DATA_DIRECTORY / 'retrieval_results' / ds / split / f'{method}.jsonl'
            records[ds, method] = {str(r['query_id']): (r['doc_ids'], r['scores'])
                                    for r in read_jsonl(path)}
    values = {m: [] for m in MODES}
    timing = {m: [] for m in MODES}
    for i, (ds, qid) in enumerate(data.keys):
        text, terms = data.texts[i], corpus[ds]
        sparse, dense, hybrid = [records[ds, method][qid]
                                  for method in ('bm25', 'dense_finetuned', 'hybrid')]
        start = time.perf_counter()
        query = terms.query(text)
        direct = direct_features(text, ds, terms, query)
        cheap = bm25_features(text, ds, terms, query, sparse, direct)
        values['bm25_probe'].append(cheap)
        timing['bm25_probe'].append((time.perf_counter()-start)*1000)
        rich = hybrid_features(text, ds, terms, query, sparse, dense, hybrid, cheap)
        values['hybrid_probe'].append(rich)
        timing['hybrid_probe'].append((time.perf_counter()-start)*1000)
        if (i+1) % 500 == 0 or i+1 == len(data.keys):
            print(f'  {i+1}/{len(data.keys)}', flush=True)
    return Prepared(data, np.asarray(data.datasets),
                    {m: np.asarray(v) for m, v in values.items()},
                    {m: np.asarray(v) for m, v in timing.items()})


def combine(train, validation):
    keys = train.data.keys + validation.data.keys
    if len(set(keys)) != len(keys):
        raise ValueError('Router train and validation overlap.')
    order = sorted(range(len(keys)), key=keys.__getitem__)
    texts = train.data.texts + validation.data.texts
    data = RouterData('router_train+validation', [keys[i] for i in order],
                      [texts[i] for i in order],
                      np.vstack([train.data.quality, validation.data.quality])[order],
                      np.vstack([train.data.latency, validation.data.latency])[order])
    return Prepared(data, np.asarray(data.datasets),
                    {m: np.vstack([train.features[m], validation.features[m]])[order] for m in MODES},
                    {m: np.r_[train.elapsed[m], validation.elapsed[m]][order] for m in MODES})


def execution_cost(latency, mode):
    t = latency.copy()
    if mode == 'bm25_probe':
        t[:, [P, D]] += t[:, B, None]
    elif mode == 'hybrid_probe':
        t[:, P] += t[:, H]
        t[:, [B, D]] = t[:, H, None]
    return t


def decide(scores, costs, policy):
    if policy['kind'] == 'fixed':
        return np.full(len(scores), METHODS.index(policy['name']), dtype=int)
    u = scores.copy()
    u -= policy['price'] * costs
    u[:, [B, P, D]] -= policy['margin']
    u[:, H] += 1e-10
    u[:, R] += policy.get('ce_bias', 0.)
    if policy.get('retain', False):
        u[:, [P, D, R]] = -np.inf
    return np.argmax(u, axis=1)


def counts(prep):
    return {ds: int((prep.domains == ds).sum()) for ds in DATASETS}


def fit_bundle(prep, retrieval_config, threads=4):
    required = {m: set() for m in MODES}
    for policies in POLICIES.values():
        for p in policies.values():
            if p['kind'] == 'gain':
                required[p['mode']].add(p['name'])
    print(f'Fitting {len(prep.domains)} queries: {counts(prep)}', flush=True)
    with threadpool_limits(threads):
        projection = QueryProjection(SEED).fit(prep.data.texts)
        text = projection.transform(prep.data.texts)
        specs, costs = {}, {}
        for mode, names in required.items():
            print(f'  {mode}: {sorted(names)}', flush=True)
            x = np.column_stack([prep.features[mode], text])
            specs[mode] = fit_models(x, prep.data.quality, names,
                                    seed=SEED, share=FIQA_SHARE,
                                    max_iter=MAX_EPOCHS, members=MEMBERS)
            t = execution_cost(prep.data.latency, mode)
            costs[mode] = {ds: t[prep.domains == ds].mean(axis=0) for ds in DATASETS}
    profiles = {}
    for name, policies in POLICIES.items():
        profiles[name] = {}
        for ds, p in policies.items():
            entry = {'policy': dict(p)}
            if p['kind'] == 'gain':
                entry.update(spec=specs[p['mode']][p['name']],
                             cost=costs[p['mode']][ds])
            profiles[name][ds] = entry
    return {'methods': METHODS, 'profiles': profiles, 'projection': projection, 'retrieval_config': retrieval_config}


def metrics(prep, actions, latency):
    q = prep.data.quality[np.arange(len(actions)), actions]
    output = {}
    for ds in ('all', *DATASETS):
        mask = np.ones(len(actions), bool) if ds == 'all' else prep.domains == ds
        output[ds] = {
            'queries': int(mask.sum()),
            'ndcg@10': float(q[mask].mean()),
            'mean_ms': float(latency[mask].mean()),
            'p95_ms': float(np.percentile(latency[mask], 95)),
            'action_counts': {method: int((actions[mask] == i).sum()) for i, method in enumerate(METHODS)}
        }
    return output


def validation_report(prep, bundle):
    prediction = {}
    with threadpool_limits(1):
        text, text_ms = [], []
        for query in prep.data.texts:
            start = time.perf_counter()
            text.append(bundle['projection'].transform([query])[0])
            text_ms.append((time.perf_counter()-start)*1000)
        text, text_ms = np.asarray(text), np.asarray(text_ms)
        for name, entries in bundle['profiles'].items():
            actions = np.empty(len(prep.domains), dtype=int)
            latency = np.empty(len(prep.domains))
            for ds, entry in entries.items():
                mask = prep.domains == ds
                p = entry['policy']
                if p['kind'] == 'fixed':
                    actions[mask] = H
                    latency[mask] = prep.data.latency[mask, H]
                    continue
                mode = p['mode']
                x = np.column_stack([prep.features[mode][mask], text[mask]])

                for row in x[:3]:
                    predict(entry['spec'], row[None, :])
                elapsed, selected = [], []
                for row in x:
                    start = time.perf_counter()
                    scores = predict(entry['spec'], row[None, :])
                    selected.append(int(decide(scores, entry['cost'], p)[0]))
                    elapsed.append((time.perf_counter()-start)*1000)
                actions[mask] = selected
                latency[mask] = (execution_cost(prep.data.latency[mask], mode)
                                 [np.arange(len(selected)), selected]
                                 + prep.elapsed[mode][mask] + text_ms[mask] + np.asarray(elapsed))
            prediction[name] = metrics(prep, actions, latency)
    baselines = {method: metrics(prep, np.full(len(prep.domains), i), prep.data.latency[:, i])
                 for i, method in enumerate(METHODS)}
    results = {**baselines, **prediction}
    destination = OUT / 'validation'
    destination.mkdir(parents=True, exist_ok=True)
    save_json(destination / 'report.json',
              {'split': 'validation', 'stage': 'before_refit', 'timing': 'retrieval replay + router overhead', 
               'policies': POLICIES, 'results': results}, indent=2)
    with (destination / 'comparison.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=['dataset', 'method', 'queries', 'ndcg@10', 'mean_ms', 'p95_ms'])
        writer.writeheader()
        for ds in ('all', *DATASETS):
            print(f'\n=== Validation - {ds.upper()} (before refit) ===')
            for name, groups in results.items():
                r = groups[ds]
                writer.writerow({'dataset': ds, 'method': name, **{k: r[k] for k in ('queries', 'ndcg@10', 'mean_ms', 'p95_ms')}})
                print(f'{name:24s} nDCG@10={r["ndcg@10"]:.4f} mean={r["mean_ms"]:8.3f} ms')
                if name in PROFILES:
                    print(f'  Actions: {r["action_counts"]}')
    print(f'Validation results: {destination}', flush=True)
    return results


class QueryRouter:
    def __init__(self, retrievers, bundle, profile, dataset, terms):
        self.r = retrievers
        self.entry = bundle['profiles'][profile][dataset]
        self.projection = bundle['projection']
        self.dataset = dataset
        self.terms = terms

    def search(self, query, k=TOP_K):
        r, entry = self.r, self.entry
        p = entry['policy']
        if p['kind'] == 'fixed':
            ids, scores = r[p['name']].search(query, k)
            return ids, scores, {'method': p['name'], 'mode': 'fixed'}
        mode = p['mode']
        sparse = r['bm25'].search(query, TOP_K)
        dense = hybrid = None
        if mode == 'hybrid_probe':
            dense = r['dense_finetuned'].search(query, TOP_K)
            hybrid = r['hybrid'].fuse_rankings(sparse[0], dense[0], TOP_K)
        x = features(mode, query, self.dataset, self.terms, sparse, dense, hybrid)
        x = np.r_[x, self.projection.transform([query])[0]][None, :]
        action = int(decide(predict(entry['spec'], x), entry['cost'], p)[0])
        method = METHODS[action]
        if action == P:
            ids, scores = r[method].search(query, k)
        elif action == B:
            ids, scores = sparse
        elif action == D:
            ids, scores = dense if dense is not None else r[method].search(query, TOP_K)
        else:
            if dense is None:
                dense = r['dense_finetuned'].search(query, TOP_K)
            if hybrid is None:
                hybrid = r['hybrid'].fuse_rankings(sparse[0], dense[0], TOP_K)
            ids, scores = hybrid if action == H else r['hybrid_rerank'].rerank_candidates(query, hybrid[0], k)
        return ids[:k], scores[:k], {'method': method, 'mode': mode}


def save_bundle(bundle, prep, path, stage, train_counts, validation_counts):
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path / 'bundle.joblib')
    save_json(path / 'manifest.json', {
        'stage': stage, 'methods': list(METHODS), 'policies': POLICIES,
        'selection': 'previous validation experiments; fixed before this run',
        'training_splits': ['router_train'] if stage == 'train_only' else ['router_train', 'validation'],
        'training_counts': counts(prep), 'router_train_counts': train_counts,
        'validation_counts': validation_counts,
        'training_queries': len(prep.domains), 'seed': SEED, 'neural_members': MEMBERS,
        'neural_max_epochs': MAX_EPOCHS, 'neural_target_fiqa_share': FIQA_SHARE,
        'neural_configs': CONFIGS,
        'internal_mlp_early_stopping_fraction': .15,
        'retrieval_config': bundle['retrieval_config']
    }, indent=2)


def train(threads=4, skip_refit=False):
    retrieval_config = load_json(PROJECT_ROOT / 'retrieval_config.json')
    print('Fixed final policies:')
    for name, policy in POLICIES.items():
        print(f'  {name}: {policy}')
    with threadpool_limits(1):
        corpus = indexes()
        tr = prepare('router_train', corpus)
    print('\n=== Stage 1: fit router_train ===')
    initial = fit_bundle(tr, retrieval_config, threads)
    with threadpool_limits(1):
        va = prepare('validation', corpus)
    validation_report(va, initial)
    save_bundle(initial, tr, MODEL / 'train_only', 'train_only', counts(tr), counts(va))
    if skip_refit:
        save_bundle(initial, tr, MODEL, 'train_only', counts(tr), counts(va))
        return
    del initial
    print('\n=== Stage 2: final refit on router_train + validation ===')
    combined = combine(tr, va)
    final = fit_bundle(combined, retrieval_config, threads)
    save_bundle(final, combined, MODEL, 'final_refit', counts(tr), counts(va))
    print(f'\n=== Final refitted routers: {MODEL} ===', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-threads', type=int, default=4)
    parser.add_argument('--skip-refit', action='store_true')
    args = parser.parse_args()
    train(args.train_threads, args.skip_refit)


if __name__ == '__main__':
    main()
