import argparse
import csv
import itertools
import time
from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from router.data import METHODS, METHOD_INDEX, load_router_data
from router.final_features import first_features, second_features
from utils import DATASETS, DATA_DIRECTORY, PROJECT_ROOT, TOP_K, load_corpus, load_json, read_jsonl, save_json

SEED = 6
OUT = DATA_DIRECTORY / 'router_results' / 'clean_cascade'
MODEL = PROJECT_ROOT / 'models' / 'query_router_clean'
STAGE1_NAMES = ('hybrid_mlp','best_later_mlp','best_later_logreg')
B, H, R = (METHOD_INDEX[m] for m in ('bm25','hybrid','hybrid_rerank'))
BUDGETS = (40.,)
PRIMARY_BUDGET = 20.
RETENTION_TOLERANCE = .005

@dataclass
class Prepared:
    data: object
    rows: dict
    x1: np.ndarray
    x2: dict
    t1: np.ndarray
    t2: dict
    @property
    def domains(self):
        return np.asarray(self.data.datasets)


def rank(row):
    return row['doc_ids'],row['scores']


def prepare(split, corpus):
    """Join cached rankings and labels; extract and time the shared gate features."""
    data = load_router_data(split)
    rows = {m: {} for m in METHODS}
    for ds, m in itertools.product(DATASETS, METHODS):
        path = DATA_DIRECTORY / 'retrieval_results' / ds / split / f'{m}.jsonl'
        for row in read_jsonl(path):
            key = ds, str(row['query_id'])
            rows[m][key] = row
    x1, t1 = [], []
    x2 = {mode: [] for mode in ('scores', 'text')}
    t2 = {mode: [] for mode in x2}
    for i, key in enumerate(data.keys):
        ds, _ = key
        text = data.texts[i]
        sparse, dense, hybrid = [rank(rows[m][key]) for m in ('bm25', 'dense_finetuned', 'hybrid')]
        start = time.perf_counter()
        first = first_features(text, ds, sparse)
        t1.append((time.perf_counter()-start)*1000)
        x1.append(first)
        for mode in x2:
            start = time.perf_counter()
            x2[mode].append(second_features(text, ds, sparse, dense, hybrid, mode, corpus[ds], first=first))
            t2[mode].append((time.perf_counter()-start)*1000)
    return Prepared(data, rows, np.array(x1), {k:np.array(v) for k,v in x2.items()},
                    np.array(t1), {k:np.array(v) for k,v in t2.items()})


def classifier(kind, y):
    if len(np.unique(y))<2: return DummyClassifier(strategy='constant',constant=int(y[0]))
    if kind=='mlp':
        return make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(32,16),activation='relu',alpha=.1,learning_rate_init=.001,max_iter=400,early_stopping=True,validation_fraction=.15,n_iter_no_change=20,random_state=SEED))
    return make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=1000,random_state=SEED))


def probability(model,x):
    pos=np.flatnonzero(model.classes_==1)
    return float(model.predict_proba(x.reshape(1,-1))[0,pos[0]]) if len(pos) else 0.


def early_exit_target(quality, target):
    """Train-only labels; best_later protects gains from the expensive stage."""
    ref=quality[:,H] if target=='hybrid' else np.maximum(quality[:,H],quality[:,R])
    return (quality[:,B]>=ref-.02-1e-12).astype(int)


def fit_models(train):
    """Fit only the three exit models and two gain models used in the paper.

    Keep hyperparameters, feature dimensions and seed from the tested version.
    These small scikit-learn models intentionally train on CPU.
    """
    q=train.data.quality
    models1={}; models2={}
    for name in STAGE1_NAMES:
        target,kind=name.rsplit('_',1)
        y=early_exit_target(q,target)
        model=classifier(kind,y); model.fit(train.x1,y)
        models1[name]=model
    delta=q[:,R]-q[:,H]
    for name,mode in [('gbdt_scores','scores'),('gbdt_text','text')]:
        model=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=7,min_samples_leaf=40,
                    l2_regularization=10.,random_state=SEED)
        model.fit(train.x2[mode],delta)
        models2[name]={'mode':mode,'kind':'gain','model':model}
    costs={ds:max(1.,float(np.median((train.data.latency[:,R]-train.data.latency[:,H])[train.domains==ds]))) for ds in DATASETS}
    gains={ds:float(np.mean(delta[train.domains==ds])) for ds in DATASETS}
    return {'stage1':models1,'stage2':models2,'cost_ms':costs,'domain_mean_gain':gains,
            'domain_quality':{ds:train.data.quality[train.domains==ds].mean(axis=0) for ds in DATASETS},
            'domain_latency':{ds:train.data.latency[train.domains==ds].mean(axis=0) for ds in DATASETS}}


def raw_score(spec,x):
    return float(np.clip(spec['model'].predict(x.reshape(1,-1))[0],-1,1))


def priority(bundle,name,x,ds):
    return raw_score(bundle['stage2'][name],x)/bundle['cost_ms'][ds]


def time_predictions(prep,bundle):
    # Per-query inference, with warmup. Feature computation has been measured
    # separately using the identical code. No batch prediction in timing.
    p1={}; h1={}; p2={}; h2={}; raw={}
    for name,model in bundle['stage1'].items():
        for x in prep.x1[:5]: probability(model,x)
        p=[]; t=[]
        for x in prep.x1:
            s=time.perf_counter(); p.append(probability(model,x)); t.append((time.perf_counter()-s)*1000)
        p1[name]=np.array(p); h1[name]=prep.t1+np.array(t)
    for name,spec in bundle['stage2'].items():
        mode=spec['mode']; xx=prep.x2[mode]
        for x in xx[:5]: raw_score(spec,x)
        p=[]; t=[]
        for x in xx:
            s=time.perf_counter(); p.append(raw_score(spec,x)); t.append((time.perf_counter()-s)*1000)
        raw[name]=np.array(p); p2[name]=raw[name]/np.array([bundle['cost_ms'][d] for d in prep.domains]); h2[name]=prep.t2[mode]+np.array(t)
    return p1,h1,p2,h2,raw


def policy_grid(train,bundle):
    # Thresholds are computed from TRAIN predictions, not validation ranks.
    first=[{'name':'off','threshold':None,'domains':[]}]
    for name in bundle['stage1']:
        for t,domains in itertools.product((.70,.85), (list(DATASETS),['scifact'])):
            first.append({'name':name,'threshold':t,'domains':domains})
    second=[{'name':'never','threshold':None},{'name':'always','threshold':None}]
    for name,spec in bundle['stage2'].items():
        p=np.array([priority(bundle,name,x,d) for x,d in zip(train.x2[spec['mode']],train.domains)])
        thresholds=np.unique(np.quantile(p,[0,.1,.25,.5,.75,.9,.95]))
        if spec['kind']=='gain': thresholds=np.unique(np.r_[thresholds,0.])
        second.extend({'name':name,'threshold':float(t)} for t in thresholds)
    # Finite, deterministic grid. No searching over test data.
    return [{'id':f'candidate_{i:04d}','stage1':a,'stage2':b} for i,(a,b) in enumerate(itertools.product(first,second))]


def decisions(prep,predictions,policy,bundle):
    p1,h1,p2,h2,_=predictions; n=len(prep.data.keys)
    a,b=policy['stage1'],policy['stage2']; active=np.isin(prep.domains,a['domains'])
    stop=np.zeros(n,dtype=bool); overhead=np.zeros(n)
    if a['name']!='off':
        stop=active & (p1[a['name']]>=a['threshold']); overhead+=np.where(active,h1[a['name']],0)
    reached=~stop
    if b['name']=='never': rerank=np.zeros(n,dtype=bool)
    elif b['name']=='always': rerank=reached.copy()
    else:
        rerank=reached & (p2[b['name']]>=b['threshold'])
        # Stage 1 feature construction was timed separately; do not compute it again.
        mode=bundle['stage2'][b['name']]['mode']
        first_needed=np.where(active,0,prep.t1)
        overhead+=np.where(reached,h2[b['name']]+first_needed,0)
    chosen=np.where(stop,B,np.where(rerank,R,H))
    idx=np.arange(n)
    quality=prep.data.quality[idx,chosen]
    latency=prep.data.latency[idx,chosen]+overhead
    return chosen,quality,latency,overhead


def budget_name(budget):
    return f'budget_{int(budget)}ms'


def normalize_budgets(budgets):
    """Always retain the reference 40 ms point; other budgets are optional."""
    return tuple(sorted({40.,*(float(b) for b in budgets)}))


def select_policies(results,prep,budgets=BUDGETS):
    learned=[r for r in results if r['policy']['stage1']['name']!='off' or r['policy']['stage2']['name'] not in ('always','never')]
    def m(r,k): return r['metrics']['all'][k]
    def best_quality(rows): return max(rows,key=lambda r:(m(r,'ndcg@10'),-m(r,'mean_latency_ms'))) if rows else None
    fallback={'id':'fixed_hybrid_fallback','stage1':{'name':'off','threshold':None,'domains':[]},'stage2':{'name':'never','threshold':None}}
    hybrid=float(prep.data.quality[:,H].mean()); ref=float(prep.data.quality[:,R].mean())
    ht=float(prep.data.latency[:,H].mean())
    keep=[r for r in learned if m(r,'ndcg@10')>=hybrid-RETENTION_TOLERANCE]
    # The retain-hybrid mode is a cheap early-exit policy; never run CE here.
    cheap=[r for r in keep if r['policy']['stage2']['name']=='never' and m(r,'mean_latency_ms')<ht]
    retain=min(cheap,key=lambda r:(m(r,'mean_latency_ms'),-m(r,'ndcg@10')))['policy'] if cheap else fallback
    good=[r for r in learned if m(r,'ndcg@10')>=max(hybrid,ref-RETENTION_TOLERANCE) and m(r,'mean_latency_ms')<=PRIMARY_BUDGET]
    gains=[r for r in learned if m(r,'ndcg@10')>hybrid and m(r,'mean_latency_ms')<=PRIMARY_BUDGET]
    efficient=[r for r in keep if m(r,'mean_latency_ms')<ht]
    if good:
        primary=min(good,key=lambda r:(m(r,'mean_latency_ms'),-m(r,'ndcg@10')))['policy']
    elif gains:
        primary=best_quality(gains)['policy']
    elif efficient:
        primary=min(efficient,key=lambda r:(m(r,'mean_latency_ms'),-m(r,'ndcg@10')))['policy']
    else:
        primary=fallback
    selected={'retain_hybrid':retain,'primary':primary}
    # Include fixed hybrid as a meaningful fallback under a feasible budget.
    # A missing operating point means no candidate met that validation budget.
    for budget in normalize_budgets(budgets):
        chosen=best_quality([r for r in learned if m(r,'mean_latency_ms')<=budget])
        if ht<=budget and (chosen is None or m(chosen,'ndcg@10')<hybrid):
            selected[budget_name(budget)]=fallback
        elif chosen:
            selected[budget_name(budget)]=chosen['policy']
        else:
            print(f'No policy satisfies the {budget:g} ms validation budget.')
    return selected


def corpus_lookup():
    return {ds:dict(zip(*load_corpus(ds))) for ds in DATASETS}


def validation_metrics(prep, chosen, quality, latency):
    """Small validation summary. Latencies are replay estimates, not live timings."""
    out = {}
    for ds in ('all', *DATASETS):
        mask = np.ones(len(quality), dtype=bool) if ds == 'all' else prep.domains == ds
        out[ds] = {
            'n': int(mask.sum()),
            'ndcg@10': float(quality[mask].mean()),
            'mean_latency_ms': float(latency[mask].mean()),
            'selection_counts': {m: int((chosen[mask] == j).sum()) for j, m in enumerate(METHODS)},
        }
    return out


def write_validation(prep, bundle, predictions, selected):
    baselines = {}
    for j, name in enumerate(METHODS):
        baselines[name] = validation_metrics(prep, np.full(len(prep.data.keys), j),
                            prep.data.quality[:,j], prep.data.latency[:,j])
    policies = {}
    for name, policy in selected.items():
        chosen, q, t, _ = decisions(prep, predictions, policy, bundle)
        policies[name] = {'policy':policy, 'metrics':validation_metrics(prep, chosen, q, t)}
    directory = OUT / 'validation'
    save_json(directory / 'report.json', {'split':'validation', 'timing':'Replay estimate: cached retrieval latency + reached router overhead',
              'baselines':baselines, 'selected':policies}, indent=2)
    rows = []
    for name, metrics in {**baselines, **{k:v['metrics'] for k,v in policies.items()}}.items():
        for ds, m in metrics.items():
            rows.append({'policy':name, 'dataset':ds, **{k:v for k,v in m.items() if k != 'selection_counts'},
                         **{f'count_{method}':n for method,n in m['selection_counts'].items()}})
    with (directory/'comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    for dataset in ('all', *DATASETS):
        title = 'Overall' if dataset == 'all' else dataset.upper()

        print(f'\n=== Validation - {title} ===')

        for row in rows:
            if row['dataset'] == dataset:
                print(
                    f"{row['policy']:25} "
                    f"nDCG@10={row['ndcg@10']:.4f}  "
                    f"mean={row['mean_latency_ms']:.3f} ms"
                )

    print(f'\nValidation results: {directory}')


def save_frozen(bundle, selected, budgets):
    MODEL.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL / 'bundle.joblib')
    manifest = {'selected_policies': selected, 'budgets_ms': list(budgets)}
    save_json(MODEL / 'manifest.json', manifest, indent=2)
    return manifest


def load_frozen():
    """Load fitted models and selected policies for inference."""
    return joblib.load(MODEL/'bundle.joblib'), load_json(MODEL/'manifest.json')


def train(budgets=BUDGETS):
    budgets = normalize_budgets(budgets)
    corpus = corpus_lookup()
    tr = prepare('router_train', corpus)
    va = prepare('validation', corpus)
    print('Fitting three early-exit classifiers and two reranking-gain models (CPU)')
    bundle = fit_models(tr)
    grid = policy_grid(tr, bundle)
    predictions = time_predictions(va, bundle)
    candidates = []
    for policy in grid:
        _, q, t, _ = decisions(va, predictions, policy, bundle)
        candidates.append({'policy':policy, 'metrics':{'all':{'ndcg@10':float(q.mean()), 'mean_latency_ms':float(t.mean())}}})
    selected = select_policies(candidates, va, budgets)
    save_frozen(bundle, selected, budgets)
    write_validation(va, bundle, predictions, selected)
    print(f'Trained router and selected policies saved to {MODEL}')


class FinalCascade:
    """Live policy. Reuses all completed work and never reads qrels."""
    def __init__(self,retrievers,bundle,policy,dataset):
        self.retrievers=retrievers; self.bundle=bundle; self.policy=policy; self.dataset=dataset
        self.doc_texts=retrievers['hybrid_rerank'].doc_texts

    def search(self,query,k=TOP_K):
        r=self.retrievers; a,b=self.policy['stage1'],self.policy['stage2']
        sparse=r['bm25'].search(query,TOP_K); first=None; prob=None; score=None
        if a['name']!='off' and self.dataset in a['domains']:
            first=first_features(query,self.dataset,sparse)
            prob=probability(self.bundle['stage1'][a['name']],first)
            if prob>=a['threshold']:
                return sparse[0][:k],sparse[1][:k],{'method':'bm25','stage1_probability':prob,'stage2_priority':None}
        dense=r['dense_finetuned'].search(query,TOP_K)
        hybrid=r['hybrid'].fuse_rankings(sparse[0],dense[0],TOP_K)
        if b['name']=='always': use_ce=True
        elif b['name']=='never': use_ce=False
        else:
            spec=self.bundle['stage2'][b['name']]
            x=second_features(query,self.dataset,sparse,dense,hybrid,spec['mode'],self.doc_texts,first=first)
            score=priority(self.bundle,b['name'],x,self.dataset); use_ce=score>=b['threshold']
        if use_ce:
            ids,scores=r['hybrid_rerank'].rerank_candidates(query,hybrid[0],k)
            method='hybrid_rerank'
        else:
            ids,scores=hybrid[0][:k],hybrid[1][:k]; method='hybrid'
        return ids,scores,{'method':method,'stage1_probability':prob,'stage2_priority':score}


def live_retrievers(dataset):
    from retrieval.run_retrieval_methods import build_retrievers
    return build_retrievers(dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budgets', type=int, nargs='+', default=[40])
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        train(args.budgets)


if __name__ == '__main__':
    main()
