"""Core pipeline: data, causal channels, samples, networks, selection, DM test.

Paths are read from environment variables so that nothing is tied to one machine:
    OIL_DATA   csv file with the nine series (see DATA.md)
    OIL_CACHE  folder with the rolling CEEMDAN cache written by decompose.py
    OIL_OUT    folder for results (validation records, forecasts, tables)
"""
import os, glob, pickle, time, json, random
os.environ.setdefault('PYTHONHASHSEED', '0')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import numpy as np, pandas as pd
from scipy import stats

DATA_PATH = os.environ.get('OIL_DATA', 'data/data.csv')
CACHE_DIR = os.environ.get('OIL_CACHE', 'cache/ceemdan_M500')
OUT_DIR = os.environ.get('OIL_OUT', 'results')
os.makedirs(OUT_DIR, exist_ok=True)

TARGETS = ['SWTI', 'FWTI']
FEATURES = ['PRO', 'COM', 'GAS', 'RDL', 'RUB', 'GOLD', 'SIL']
ALL_COLS = TARGETS + FEATURES
M, L_MAX, K_FIX = 500, 80, 6          # decomposition window, stored columns, fixed channels
VAL_SEEDS = (42, 0, 123)
N_COMP = 3                            # dimensions kept by KPCA / UMAP


# ----------------------------------------------------------------------------
# Data, split, normalisation (statistics from the training block only)
# ----------------------------------------------------------------------------
def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df['DATE'] = pd.to_datetime(df['DATE'])
    df = df.set_index('DATE').sort_index()[ALL_COLS]
    raw = {'train': df.loc['1997-01-01':'2011-12-31'],
           'val':   df.loc['2012-01-01':'2014-12-31'],
           'test':  df.loc['2015-01-01':'2019-02-28']}
    mu, sd = raw['train'].mean(), raw['train'].std()
    norm = {k: (v - mu) / sd for k, v in raw.items()}
    return raw, norm, mu, sd


# ----------------------------------------------------------------------------
# Environment (GPU, determinism)
# ----------------------------------------------------------------------------
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    tf.config.set_visible_devices(gpus[0], 'GPU')
    tf.config.experimental.set_memory_growth(gpus[0], True)
tf.config.experimental.enable_op_determinism()


def set_seed(s):
    tf.keras.utils.set_random_seed(s)


set_seed(42)
raw, norm, mu, sd = load_data()


# ----------------------------------------------------------------------------
# KPCA and UMAP, fitted on the training block only
# ----------------------------------------------------------------------------
def build_exog(KPCA_GAMMA=0.01, KPCA_ALPHA=0.1, UMAP_NEIGHBORS=10, UMAP_MIN_DIST=0.1):
    from sklearn.decomposition import KernelPCA
    from sklearn.preprocessing import RobustScaler
    import umap
    X = {k: v[FEATURES].values for k, v in norm.items()}
    exog = {}
    kpca = KernelPCA(n_components=N_COMP, kernel='rbf', gamma=KPCA_GAMMA, alpha=KPCA_ALPHA)
    kp = {'train': kpca.fit_transform(X['train'])}
    kp['val'], kp['test'] = kpca.transform(X['val']), kpca.transform(X['test'])
    exog['KPCA'] = {k: pd.DataFrame(a, index=norm[k].index,
                                    columns=[f'KPCA_{i+1}' for i in range(N_COMP)]) for k, a in kp.items()}
    reducer = umap.UMAP(n_components=N_COMP, n_neighbors=UMAP_NEIGHBORS, min_dist=UMAP_MIN_DIST,
                        random_state=42, transform_seed=42)
    um = {'train': reducer.fit_transform(X['train'])}
    um['val'], um['test'] = reducer.transform(X['val']), reducer.transform(X['test'])
    sc = RobustScaler().fit(um['train'])
    exog['UMAP'] = {k: pd.DataFrame(sc.transform(a), index=norm[k].index,
                                    columns=[f'UMAP_{i+1}' for i in range(N_COMP)]) for k, a in um.items()}
    return exog


EXOG = build_exog()


# ----------------------------------------------------------------------------
# Rolling CEEMDAN cache -> six fixed channels (rule A: first five IMFs, sum of the rest)
# ----------------------------------------------------------------------------
def load_cache(target, n_series, cache_dir=None, m=None):
    cache_dir, m = cache_dir or CACHE_DIR, m or M
    files = sorted(glob.glob(f'{cache_dir}/**/{target}_M{m}_*.pkl', recursive=True))
    origins, imfs = [], []
    for f in files:
        with open(f, 'rb') as fh:
            d = pickle.load(fh)
        origins.append(d['origins']); imfs += d['imfs']
    origins = np.concatenate(origins)
    assert (np.diff(origins) == 1).all() and len(origins) == n_series - (m - 1), 'incomplete cache'
    return origins, imfs


def to_fixed_channels(imfs, k_fix):
    K = imfs.shape[0]
    out = np.zeros((k_fix, imfs.shape[1]))
    keep = min(K - 1, k_fix - 1)
    out[:keep] = imfs[:keep]
    out[k_fix - 1] = imfs[keep:].sum(0)
    return out


CH, DATES, SPLIT = {}, {}, {}
for tgt in TARGETS:
    s = pd.concat([norm[k][tgt] for k in ('train', 'val', 'test')])
    origins, imfs = load_cache(tgt, len(s))
    CH[tgt] = np.stack([to_fixed_channels(a, K_FIX) for a in imfs])
    win = np.stack([s.values[t - L_MAX + 1: t + 1] for t in origins])
    assert np.abs(CH[tgt].sum(1) - win).max() < 1e-6, 'channels do not rebuild the series'
    DATES[tgt] = s.index[origins]
    SPLIT[tgt] = np.where(DATES[tgt] <= '2011-12-31', 'train',
                          np.where(DATES[tgt] <= '2014-12-31', 'val', 'test'))


# ----------------------------------------------------------------------------
# Samples
# ----------------------------------------------------------------------------
FULL_Y = {t: pd.concat([norm[k][t] for k in ('train', 'val', 'test')]) for t in TARGETS}
EXOG_FULL = {r: pd.concat([EXOG[r][k] for k in ('train', 'val', 'test')]) for r in EXOG}


def _origin_index(target, h):
    y_full, idx_all = FULL_Y[target].values, FULL_Y[target].index
    origins = np.arange(M - 1, len(y_full))
    split_full = np.where(idx_all <= '2011-12-31', 'train',
                          np.where(idx_all <= '2014-12-31', 'val', 'test'))
    for sp in ('train', 'val', 'test'):
        i = np.where(SPLIT[target] == sp)[0]
        t = origins[i]
        # the target date must fall in the same block as the origin
        ok = (t + h < len(y_full)) & (split_full[np.minimum(t + h, len(y_full) - 1)] == sp)
        yield sp, i[ok], t[ok]


def build_samples(target, reduc, L, h):
    y_full, idx_all = FULL_Y[target].values, FULL_Y[target].index
    out = {}
    for sp, i, t in _origin_index(target, h):
        parts = [CH[target][i][:, :, -L:].transpose(0, 2, 1)]
        if reduc is not None:
            ex = EXOG_FULL[reduc].values
            parts.append(np.stack([ex[tt - L + 1: tt + 1] for tt in t]))
        Xs = np.concatenate(parts, axis=2).astype(np.float32)
        out[sp] = {'X': Xs, 'y': y_full[t + h].astype(np.float32),
                   'y_origin': y_full[t].astype(np.float32), 'dates': idx_all[t + h]}
        assert np.abs(Xs[:, -1, :K_FIX].sum(1) - out[sp]['y_origin']).max() < 1e-5
    return out


def build_samples_comp(target, reduc, L, h):
    y_full, idx_all = FULL_Y[target].values, FULL_Y[target].index
    out = {}
    for sp, i, t in _origin_index(target, h):
        d = {'chan': CH[target][i][:, :, -L:].astype(np.float32),
             'E0': CH[target][i][:, :, -1],
             'E1': CH[target][i + h][:, :, -1],
             'y': y_full[t + h].astype(np.float32),
             'y_origin': y_full[t].astype(np.float32),
             'dates': idx_all[t + h]}
        d['exog'] = (np.stack([EXOG_FULL[reduc].values[tt - L + 1: tt + 1] for tt in t]).astype(np.float32)
                     if reduc is not None else None)
        assert np.abs(d['E1'].sum(1) - d['y']).max() < 1e-5
        assert np.abs(d['E0'].sum(1) - d['y_origin']).max() < 1e-5
        out[sp] = d
    return out


# ----------------------------------------------------------------------------
# Networks
# ----------------------------------------------------------------------------
def build_gru(L, n_feat, units=64, dropout=0.15):
    """Component network: GRU(64) - GRU(32) - Dense(16) - Dense(1)."""
    m = models.Sequential([
        layers.Input(shape=(L, n_feat)),
        layers.GRU(units, return_sequences=True), layers.Dropout(dropout),
        layers.GRU(units // 2), layers.Dropout(dropout),
        layers.Dense(16, activation='relu'), layers.Dense(1)])
    m.compile(optimizer=optimizers.Adam(1e-3), loss='mae')
    return m


def build_rnn(kind, L, n_feat, units=100, dropout=0.15):
    """Benchmark network on the price series: two recurrent layers of 100 units."""
    Layer = layers.GRU if kind == 'GRU' else layers.LSTM
    m = models.Sequential([
        layers.Input(shape=(L, n_feat)),
        Layer(units, return_sequences=True), layers.Dropout(dropout),
        Layer(units), layers.Dropout(dropout), layers.Dense(1)])
    m.compile(optimizer=optimizers.Adam(1e-3), loss='mae')
    return m


def _cbs():
    return [callbacks.EarlyStopping(monitor='val_loss', patience=15, min_delta=1e-5, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-6)]


def _raw_inputs(d, reduc):
    price = d['X'][:, :, :K_FIX].sum(2, keepdims=True)       # exact price history
    return price if reduc is None else np.concatenate([price, d['X'][:, :, K_FIX:]], axis=2)


def _pack(va, te, pv, pt, best_eps, secs):
    return {'pv': pv.astype(np.float64), 'pt': pt.astype(np.float64),
            'yv': va['y'], 'yt': te['y'], 'y0v': va['y_origin'], 'y0t': te['y_origin'],
            'dates_t': np.array(te['dates'].strftime('%Y-%m-%d')),
            'val_mae': float(np.mean(np.abs(pv - va['y']))),
            'test_mae': float(np.mean(np.abs(pt - te['y']))),
            'best_epochs': best_eps, 'time': secs}


def fit_validate_comp(target, reduc, L, h, seed, delta=False, epochs=80):
    smp = build_samples_comp(target, reduc, L, h)
    tr, va = smp['train'], smp['val']

    def feats(d, k):
        c = d['chan'][:, k, :, None]
        return c if d['exog'] is None else np.concatenate([c, d['exog']], axis=2)
    pred = np.zeros(len(va['y']), dtype=np.float64)
    best_eps, t0 = [], time.time()
    for k in range(K_FIX):
        set_seed(seed + 1000 * k)
        off_tr = tr['E0'][:, k] if delta else 0.0
        off_va = va['E0'][:, k] if delta else 0.0
        Xtr, Xva = feats(tr, k), feats(va, k)
        model = build_gru(L, Xtr.shape[2])
        hist = model.fit(Xtr, tr['E1'][:, k] - off_tr, validation_data=(Xva, va['E1'][:, k] - off_va),
                         epochs=epochs, batch_size=32, callbacks=_cbs(), verbose=0)
        pred += model.predict(Xva, verbose=0).flatten() + off_va
        best_eps.append(int(np.argmin(hist.history['val_loss'])) + 1)
        tf.keras.backend.clear_session()
    return {'val_mae': float(np.mean(np.abs(pred - va['y']))), 'best_epochs': best_eps, 'time': time.time() - t0}


def fit_validate_raw(target, kind, reduc, L, h, seed, delta, epochs=80):
    smp = build_samples(target, reduc, L, h)
    tr, va = smp['train'], smp['val']
    off = lambda d: d['y_origin'] if delta else 0.0
    Xtr, Xva = _raw_inputs(tr, reduc), _raw_inputs(va, reduc)
    t0 = time.time()
    set_seed(seed)
    model = build_rnn(kind, L, Xtr.shape[2])
    hist = model.fit(Xtr, tr['y'] - off(tr), validation_data=(Xva, va['y'] - off(va)),
                     epochs=epochs, batch_size=32, callbacks=_cbs(), verbose=0)
    pred = model.predict(Xva, verbose=0).flatten() + off(va)
    tf.keras.backend.clear_session()
    return {'val_mae': float(np.mean(np.abs(pred - va['y']))),
            'persist': float(np.mean(np.abs(va['y_origin'] - va['y']))),
            'n_val': int(len(va['y'])),
            'best_epoch': int(np.argmin(hist.history['val_loss'])) + 1,
            'time': time.time() - t0}


def predict_raw(target, kind, reduc, L, h, seed, delta, epochs=80):
    smp = build_samples(target, reduc, L, h)
    tr, va, te = smp['train'], smp['val'], smp['test']
    off = lambda d: d['y_origin'] if delta else 0.0
    Xtr, Xva, Xte = (_raw_inputs(d, reduc) for d in (tr, va, te))
    t0 = time.time()
    set_seed(seed)
    model = build_rnn(kind, L, Xtr.shape[2])
    hist = model.fit(Xtr, tr['y'] - off(tr), validation_data=(Xva, va['y'] - off(va)),
                     epochs=epochs, batch_size=32, callbacks=_cbs(), verbose=0)
    pv = model.predict(Xva, verbose=0).flatten() + off(va)
    pt = model.predict(Xte, verbose=0).flatten() + off(te)
    tf.keras.backend.clear_session()
    return _pack(va, te, pv, pt, [int(np.argmin(hist.history['val_loss'])) + 1], time.time() - t0)


def predict_comp(target, reduc, L, h, seed, delta=True, epochs=80):
    smp = build_samples_comp(target, reduc, L, h)
    tr, va, te = smp['train'], smp['val'], smp['test']

    def feats(d, k):
        c = d['chan'][:, k, :, None]
        return c if d['exog'] is None else np.concatenate([c, d['exog']], axis=2)
    pv = np.zeros(len(va['y']), dtype=np.float64)
    pt = np.zeros(len(te['y']), dtype=np.float64)
    best_eps, t0 = [], time.time()
    for k in range(K_FIX):
        set_seed(seed + 1000 * k)
        o_tr = tr['E0'][:, k] if delta else 0.0
        o_va = va['E0'][:, k] if delta else 0.0
        o_te = te['E0'][:, k] if delta else 0.0
        Xtr, Xva, Xte = feats(tr, k), feats(va, k), feats(te, k)
        model = build_gru(L, Xtr.shape[2])
        hist = model.fit(Xtr, tr['E1'][:, k] - o_tr, validation_data=(Xva, va['E1'][:, k] - o_va),
                         epochs=epochs, batch_size=32, callbacks=_cbs(), verbose=0)
        pv += model.predict(Xva, verbose=0).flatten() + o_va
        pt += model.predict(Xte, verbose=0).flatten() + o_te
        best_eps.append(int(np.argmin(hist.history['val_loss'])) + 1)
        tf.keras.backend.clear_session()
    return _pack(va, te, pv, pt, best_eps, time.time() - t0)


# ----------------------------------------------------------------------------
# Diebold-Mariano test
# ----------------------------------------------------------------------------
def dm_test(e1, e2, h):
    """e1, e2: absolute errors. Positive statistic: model 2 is more accurate than model 1.
    Bartlett-weighted variance with h-1 lags and the Harvey-Leybourne-Newbold correction."""
    d = np.asarray(e1) - np.asarray(e2)
    n = len(d)
    dc = d - d.mean()
    L = max(h - 1, 0)
    gam = [(dc[l:] * dc[:n - l]).sum() / n for l in range(L + 1)]
    var = gam[0] + 2 * sum((1 - l / (L + 1)) * gam[l] for l in range(1, L + 1))
    stat = d.mean() / np.sqrt(var / n)
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * (1 - stats.t.cdf(abs(stat), df=n - 1))
    return float(stat), float(p)
