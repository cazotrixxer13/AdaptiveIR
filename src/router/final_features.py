import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from router.bm25_probe import make_features, CHEAP_FEATURE_NAMES, TOKEN_PATTERN, query_features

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


class CorpusTerms:
    def __init__(self, texts):
        self.ids = {doc: i for i, doc in enumerate(texts)}
        vectorizer = CountVectorizer(token_pattern=TOKEN_PATTERN.pattern, dtype=np.int32)
        self.counts = vectorizer.fit_transform(texts.values()).tocsr()
        self.vocab = vectorizer.vocabulary_
        df = np.bincount(self.counts.indices, minlength=self.counts.shape[1])
        self.idf = np.log1p((len(texts) - df + .5) / (df + .5))
        self.lengths = np.asarray(self.counts.sum(axis=1)).ravel()
        self.norms = np.sqrt(self.counts.power(2) @ (self.idf ** 2))

    def query(self, text):
        words = TOKEN_PATTERN.findall(text.lower())
        idx = [self.vocab[w] for w in words if w in self.vocab]
        terms, tf = np.unique(np.asarray(idx, dtype=int), return_counts=True)
        return terms, tf, self.idf[terms], len(words)

    def stats(self, query):
        terms, tf, weights, n = query
        return np.array([len(terms) / max(n, 1), tf.sum() / max(n, 1),
                         weights.mean() if len(weights) else 0.,
                         weights.max() if len(weights) else 0.,
                         weights.min() if len(weights) else 0.,
                         weights.std() if len(weights) else 0.])

    def match(self, query, ids):
        if not ids:
            return np.zeros((0, 6), dtype=np.float32)
        terms, tf, weights, _ = query
        ix = np.asarray([self.ids[d] for d in ids])
        lengths = self.lengths[ix]
        if not len(terms):
            return np.column_stack([np.zeros((len(ix), 5)), np.log1p(lengths)]).astype(np.float32)
        counts = self.counts[ix][:, terms].toarray()
        present = counts > 0
        qw = weights * tf
        rare = weights >= np.median(weights)
        cosine = (counts @ (qw * weights)) / (self.norms[ix] * np.linalg.norm(qw) + 1e-8)
        return np.column_stack([present.mean(axis=1), present @ weights / (weights.sum() + 1e-8),
                                cosine, np.log1p(counts) @ weights / (weights.sum() + 1e-8),
                                present[:, rare].mean(axis=1), np.log1p(lengths)])


def aggregate(x):
    if not len(x):
        return np.zeros(24)
    return np.r_[x[0], x[:3].mean(0), x[:10].max(0), x[:10].mean(0)]


def score_shape(ranking):
    scores = np.round(np.asarray(ranking[1], dtype=float), 6)
    if not len(scores):
        return np.zeros(12)
    spread = max(1e-8, float(scores[0] - scores[-1]))
    ranks = np.minimum([1, 2, 4, 9, 19, 49], len(scores) - 1)
    return np.r_[(scores[0] - scores[ranks]) / spread,
                 scores[ranks] / (abs(scores[0]) + 1e-8)]


def direct_features(text, dataset, terms, query):
    words = TOKEN_PATTERN.findall(text.lower())
    first = words[0] if words else ''
    cues = ['what', 'how', 'why', 'when', 'where', 'who', 'which', 'is', 'can', 'should', 'does']
    return np.r_[query_features(text, dataset), terms.stats(query),
                 [float(first == cue) for cue in cues],
                 sum(c.isupper() for c in text) / max(1, len(text)),
                 sum(not c.isalnum() and not c.isspace() for c in text) / max(1, len(text))]


def bm25_features(text, dataset, terms, query, sparse, direct):
    old = first_features(text, dataset, sparse)
    return np.r_[old, direct[10:], score_shape(sparse), aggregate(terms.match(query, sparse[0][:10]))]


def hybrid_features(text, dataset, terms, query, sparse, dense, hybrid, cheap):
    old = second_features(text, dataset, sparse, dense, hybrid, mode='scores', first=cheap[:24])
    return np.r_[old, cheap[24:], score_shape(dense), score_shape(hybrid),
                 aggregate(terms.match(query, dense[0][:10])),
                 aggregate(terms.match(query, hybrid[0][:10]))]


class QueryProjection:
    def __init__(self, seed):
        self.seed = seed
        self.parts = []

    def fit(self, texts):
        self.parts = []
        for analyzer, ngram, target in [('word', (1, 2), 48), ('char_wb', (3, 5), 32)]:
            vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram,
                                         min_df=2, max_features=15000,
                                         sublinear_tf=True, dtype=np.float32)
            try:
                x = vectorizer.fit_transform(texts)
            except ValueError:
                continue
            n = min(target, x.shape[0] - 1, x.shape[1] - 1)
            if n < 1:
                continue
            svd = TruncatedSVD(n_components=n, n_iter=7, random_state=self.seed)
            svd.fit(x)
            self.parts.append((vectorizer, svd))
        return self

    def transform(self, texts):
        return np.hstack([svd.transform(vec.transform(texts)) for vec, svd in self.parts]) if self.parts else np.zeros((len(texts), 0))


def features(mode, text, dataset, terms, sparse, dense=None, hybrid=None):
    query = terms.query(text)
    direct = direct_features(text, dataset, terms, query)
    cheap = bm25_features(text, dataset, terms, query, sparse, direct)
    if mode == 'bm25_probe':
        return cheap
    if mode == 'hybrid_probe':
        return hybrid_features(text, dataset, terms, query, sparse, dense, hybrid, cheap)
    raise ValueError(mode)
