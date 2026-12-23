from dataclasses import dataclass
from itertools import combinations
import inspect
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

B, P, D, H, R = range(5)
DELTAS = [B, P, D, R]
PAIRS = list(combinations(range(5), 2))
INCIDENCE = np.zeros((len(PAIRS), 5))
for i, (a, b) in enumerate(PAIRS):
    INCIDENCE[i, a], INCIDENCE[i, b] = 1., -1.
PAIR_TO_SCORES = np.linalg.pinv(INCIDENCE).T.astype(np.float32)
CONFIGS = {
    'nn_compact': ('multitask', (128, 64), 2.),
    'nn_wide_gain': ('gain', (512, 256, 128, 64), 5.),
    'nn_deep_multitask': ('multitask', (256, 256, 128, 64, 32), 4.),
    'nn_pairwise': ('pairwise', (256, 128, 128, 64), 4.),
    'nn_rerank_specialist': ('specialist', (256, 128, 64, 32), 4.)
}

def target_matrix(quality, task):
    q = np.asarray(quality, dtype=np.float32)
    delta = q[:, DELTAS] - q[:, H, None]
    if task == 'gain':
        return delta
    positive, negative = np.maximum(delta, 0), np.maximum(-delta, 0)
    prefer = np.tanh(delta / .08)
    if task == 'multitask':
        return np.column_stack([delta, q, positive, negative, prefer])
    pair = np.column_stack([q[:, a]-q[:, b] for a,b in PAIRS])
    if task == 'pairwise':
        return np.column_stack([pair, np.tanh(pair/.08), delta, q])
    if task == 'specialist':
        r = delta[:, -1:]
        return np.column_stack([delta, r, r, positive[:, -1:], negative[:, -1:],
                                np.tanh(r/.05), (r > .02).astype(np.float32),
                                (r < -.02).astype(np.float32)])
    raise ValueError(task)

def domain_weights(x, target_fiqa_share=.75):
    sci = np.asarray(x)[:, 0] > .5
    share = sci.mean()
    if share <= 0 or share >= 1:
        return np.ones(len(x))
    w = np.where(sci, (1-target_fiqa_share)/share, target_fiqa_share/(1-share))
    return w / w.mean()

@dataclass
class FrozenMLP:
    mean: np.ndarray
    scale: np.ndarray
    weights: list
    biases: list
    target_mean: np.ndarray
    target_scale: np.ndarray

    def predict(self, x):
        z = (np.asarray(x,dtype=np.float32)-self.mean)/self.scale
        z = np.clip(z, -12, 12)
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = z @ w + b
            if i+1 < len(self.weights):
                z = np.maximum(z, 0.)
        return z*self.target_scale + self.target_mean

def fit_network(x, q, name, seed, share=.75, max_iter=250):
    task, widths, alpha = CONFIGS[name]
    x = np.asarray(x, dtype=np.float32)
    weights = domain_weights(x, share)
    scaler = StandardScaler().fit(x, sample_weight=weights)
    invalid = ~np.isfinite(scaler.scale_) | (scaler.scale_ <= 0)
    if invalid.any():
        scaler.scale_[invalid] = 1.
    xx = np.clip(scaler.transform(x), -12, 12).astype(np.float32)
    targets = target_matrix(q, task).astype(np.float32)
    mean = np.average(targets, axis=0, weights=weights)
    std = np.sqrt(np.average((targets-mean)**2, axis=0, weights=weights))

    scale = np.maximum(std, .08)
    yy = ((targets-mean)/scale).astype(np.float32)
    model = MLPRegressor(hidden_layer_sizes=widths, activation='relu',
                         solver='adam', alpha=alpha, batch_size=min(128, len(x)),
                         learning_rate_init=.0007, max_iter=max_iter,
                         early_stopping=True, validation_fraction=.15,
                         n_iter_no_change=20, tol=.0002, random_state=seed)
    
    if 'sample_weight' in inspect.signature(model.fit).parameters:
        model.fit(xx, yy, sample_weight=weights)
    else:
        print('  sklearn < 1.7: using unweighted neural training', flush=True)
        model.fit(xx, yy)
    frozen = FrozenMLP(scaler.mean_.astype(np.float32), scaler.scale_.astype(np.float32),
                       [w.astype(np.float32) for w in model.coefs_],
                       [b.astype(np.float32) for b in model.intercepts_],
                       mean.astype(np.float32), scale.astype(np.float32))

    expected = model.predict(xx[:8]) * scale + mean
    actual = frozen.predict(x[:8])
    np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-4)
    print(f'    {name}: {model.n_iter_} epochs, '
          f'{sum(w.size+b.size for w,b in zip(frozen.weights,frozen.biases)):,} parameters', flush=True)
    return frozen

@dataclass
class GainHead:
    network: FrozenMLP
    task: str

    def predict(self, x):
        y = self.network.predict(x)
        if self.task == 'gain':
            delta = y[:, :4]
        elif self.task == 'multitask':
            q = np.clip(y[:, 4:9], 0, 1)
            pos = np.clip(y[:, 9:13], 0, 1)
            neg = np.clip(y[:, 13:17], 0, 1)
            delta = .5*y[:, :4] + .25*(q[:, DELTAS]-q[:,H,None]) + .25*(pos-neg)
        elif self.task == 'pairwise':
            score = y[:, :10] @ PAIR_TO_SCORES
            q = np.clip(y[:, 24:29], 0, 1)
            delta = .5*(score[:,DELTAS]-score[:,H,None]) + .25*y[:,20:24] + .25*(q[:,DELTAS]-q[:,H,None])
        elif self.task == 'specialist':
            delta = y[:, :4].copy()
            delta[:, -1] = .5*y[:, [3,4,5]].mean(axis=1) + .5*(np.clip(y[:,6],0,1)-np.clip(y[:,7],0,1))
        else:
            raise ValueError(self.task)
        return np.clip(delta, -1, 1)

def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=40.))


def mlp(seed):
    return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), MLPRegressor(
        hidden_layer_sizes=(128, 64, 32), alpha=1., batch_size=128,
        learning_rate_init=.001, max_iter=200, early_stopping=True,
        validation_fraction=.15, n_iter_no_change=15, random_state=seed,
    )), transformer=StandardScaler())


def tree(seed):
    return HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=9,
        min_samples_leaf=30, learning_rate=.07, l2_regularization=8.,
        early_stopping=False, random_state=seed)


def fit_models(x, q, names, seed=6, share=.75, max_iter=250, members=2):
    names = set(names)
    spec = {}
    required = (names & set(CONFIGS))
    if 'nn_ensemble' in names:
        required.update(CONFIGS)
    heads = {}
    for name, (task, _, _) in CONFIGS.items():
        if name not in required:
            continue
        heads[name] = [GainHead(fit_network(x, q, name, seed+101*j, share, max_iter), task)
                       for j in range(members)]
        if name in names:
            spec[name] = {'kind': 'gain', 'models': heads[name]}
    if 'nn_ensemble' in names:
        spec['nn_ensemble'] = {'kind': 'gain',
                               'models': [head for name in CONFIGS for head in heads[name]]}

    if 'ridge' in names or 'blend' in names:
        y = q[:, DELTAS] - q[:, H, None]
        linear = ridge().fit(x, y)
        if 'ridge' in names:
            spec['ridge'] = {'kind': 'gain', 'models': [linear]}
        if 'blend' in names:
            print('    fitting classic Ridge + GBDT + three MLP blend', flush=True)
            gbdt = MultiOutputRegressor(tree(seed), n_jobs=1).fit(x, y)
            mlps = [mlp(seed+j).fit(x, y) for j in range(3)]
            spec['blend'] = {'kind': 'gain', 'models': [linear, gbdt, *mlps], 'weights': [1/3, 1/3, 1/9, 1/9, 1/9]}
    return spec


def predict(spec, x):
    values = [np.asarray(m.predict(x)) for m in spec['models']]
    delta = np.average(values, axis=0, weights=spec.get('weights'))
    out = np.zeros((len(x), 5))
    out[:, DELTAS] = np.clip(delta, -1, 1)
    return out
