"""Features observable BEFORE the Cross-Encoder; shared offline and live.

No relevance judgments, CE outputs, latency labels, IDs as numeric inputs or
cached router-train-only statistics. IDs are used only for rank agreement.
"""
import numpy as np
from router.bm25_probe import make_features, CHEAP_FEATURE_NAMES, TOKEN_PATTERN

DENSE_NAMES = ('dense_count','dense_top1','dense_top2','dense_top10',
               'dense_top1_gap2','dense_top1_gap10','dense_mean10','dense_std10',
               'dense_mean100','dense_std100','dense_top1_gap100')
AGREEMENT_NAMES = tuple(f'{pair}_overlap{k}' for pair in ('sd','sh','dh') for k in (1,5,10,20,100)) + (
    'sd_prefix_agreement','s_top1_dense_rank','d_top1_sparse_rank',
    'hybrid_top1_sparse_rank','hybrid_top1_dense_rank')
HYBRID_NAMES = ('hybrid_count','hybrid_top1','hybrid_gap2','hybrid_gap10','hybrid_std10')
TEXT_NAMES = ('top1_query_coverage','top3_mean_query_coverage','top3_max_query_coverage',
              'top3_mean_jaccard','top1_exact_phrase','top3_exact_phrase_fraction',
              'top3_mean_doc_tokens','top3_mean_query_bigram_coverage')
SCORE_NAMES = CHEAP_FEATURE_NAMES + DENSE_NAMES + AGREEMENT_NAMES + HYBRID_NAMES
FEATURE_NAMES = SCORE_NAMES + TEXT_NAMES


def clean_ranking(ids, scores):
    ids = list(ids)
    scores = np.round(np.asarray(list(scores), dtype=float), 6)
    return ids, scores


def first_features(text, dataset, sparse):
    _, scores = clean_ranking(*sparse)
    return make_features(text, dataset, scores)


def score_stats(scores):
    a = np.asarray(scores, dtype=float)
    if not len(a):
        return np.zeros(len(DENSE_NAMES))
    b = a[:10]
    return np.array([len(a),a[0],a[min(1,len(a)-1)],b[-1],
                     a[0]-a[min(1,len(a)-1)],a[0]-b[-1],b.mean(),b.std(),
                     a.mean(),a.std(),a[0]-a[-1]])


def overlap(a,b,k):
    return len(set(a[:k]) & set(b[:k])) / k


def rank_of(doc, ranking):
    # Normalized rank, 1.01 for absent. No document-ID encoding.
    return (ranking.index(doc)+1)/100 if doc is not None and doc in ranking else 1.01


def second_features(text, dataset, sparse, dense, hybrid, mode='scores', doc_texts=None, first=None):
    if first is None:
        first = first_features(text,dataset,sparse)
    s,_ = clean_ranking(*sparse); d,ds = clean_ranking(*dense); h,hs = clean_ranking(*hybrid)
    agreement = [overlap(a,b,k) for a,b in ((s,d),(s,h),(d,h)) for k in (1,5,10,20,100)]
    agreement += [np.mean([overlap(s,d,k) for k in (1,3,5,10,20,50,100)]),
                  rank_of(s[0] if s else None,d),rank_of(d[0] if d else None,s),
                  rank_of(h[0] if h else None,s),rank_of(h[0] if h else None,d)]
    stats = score_stats(hs)
    hstats = stats[[0,1,4,5,7]]
    out = np.concatenate([first,score_stats(ds),agreement,hstats])
    if mode == 'text':
        out = np.concatenate([out, lexical_features(text,h,doc_texts)])
    return out


def lexical_features(query, ids, doc_texts):
    q = TOKEN_PATTERN.findall(query.lower()); qs=set(q)
    qb=set(zip(q,q[1:])); phrase=' '.join(q)
    coverage=[]; jac=[]; exact=[]; lengths=[]; bigrams=[]
    for doc in ids[:3]:
        t=TOKEN_PATTERN.findall(doc_texts[doc].lower()); ts=set(t)
        coverage.append(len(qs & ts)/max(1,len(qs)))
        jac.append(len(qs & ts)/max(1,len(qs | ts)))
        exact.append(float(bool(q) and (' '+phrase+' ') in (' '+' '.join(t)+' ')))
        lengths.append(len(t))
        bigrams.append(len(qb & set(zip(t,t[1:])))/max(1,len(qb)))
    if not coverage:
        return np.zeros(len(TEXT_NAMES))
    return np.array([coverage[0],np.mean(coverage),max(coverage),np.mean(jac),exact[0],
                     np.mean(exact),np.mean(lengths),np.mean(bigrams)])
