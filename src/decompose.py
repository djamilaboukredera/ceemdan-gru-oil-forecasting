"""Rolling (causal) CEEMDAN decomposition.

For every forecast origin t, the series s[t-M+1 : t+1] is decomposed on its own, so no value after t
enters the decomposition. Only the last L_MAX columns of each IMF are stored.
Output: one pickle per block of CHUNK origins in $OIL_CACHE (the run can be resumed).

    python src/decompose.py            # both targets, M = 500
"""
import os, sys, time, pickle, pathlib
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from PyEMD import CEEMDAN

DATA_PATH = os.environ.get('OIL_DATA', 'data/data.csv')
CACHE = pathlib.Path(os.environ.get('OIL_CACHE', 'cache/ceemdan_M500'))
CACHE.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get('OIL_JOBS', 4))

TARGETS = ['SWTI', 'FWTI']
FEATURES = ['PRO', 'COM', 'GAS', 'RDL', 'RUB', 'GOLD', 'SIL']
M, L_MAX, CHUNK = 500, 80, 200

df = pd.read_csv(DATA_PATH)
df['DATE'] = pd.to_datetime(df['DATE'])
df = df.set_index('DATE').sort_index()[TARGETS + FEATURES]
raw = {'train': df.loc['1997-01-01':'2011-12-31'],
       'val':   df.loc['2012-01-01':'2014-12-31'],
       'test':  df.loc['2015-01-01':'2019-02-28']}
mu, sd = raw['train'].mean(), raw['train'].std()
norm = {k: (v - mu) / sd for k, v in raw.items()}


def ceemdan_window(x, seed=42, trials=100, epsilon=0.005):
    c = CEEMDAN(trials=trials, epsilon=epsilon, seed=seed, parallel=False)
    c.noise_seed(seed)
    imfs = c(x)                                      # (K, M): high frequency -> residue
    assert np.abs(imfs.sum(0) - x).max() < 1e-8      # exact reconstruction
    return imfs[:, -L_MAX:].copy()


def decompose_target(target):
    s = pd.concat([norm[k][target] for k in ('train', 'val', 'test')]).values
    origins = np.arange(M - 1, len(s))
    t_start = time.time()
    for c0 in range(0, len(origins), CHUNK):
        f = CACHE / f'{target}_M{M}_{c0:05d}.pkl'
        if f.exists():
            continue
        idx = origins[c0:c0 + CHUNK]
        out = Parallel(n_jobs=N_JOBS)(delayed(ceemdan_window)(s[t - M + 1: t + 1]) for t in idx)
        with open(f, 'wb') as fh:
            pickle.dump({'origins': idx, 'imfs': out}, fh)
        print(f'{target} | {c0 + len(idx):>5}/{len(origins)} origins | {(time.time() - t_start) / 60:6.1f} min', flush=True)


if __name__ == '__main__':
    for tgt in TARGETS:
        decompose_target(tgt)
