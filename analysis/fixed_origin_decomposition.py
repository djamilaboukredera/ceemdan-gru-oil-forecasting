"""Supplementary analysis (see README). Run after run_test.py."""
import os, sys, glob
_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src')
RESULTS = os.environ.get('OIL_OUT', 'results')
os.makedirs(RESULTS, exist_ok=True)
# Run in one shared namespace with the pipeline, so that the helpers see any override made below.
for _f in ('pipeline.py', 'selection.py', 'run_test.py'):
    _code = open(os.path.join(_src, _f)).read()
    _code = _code.replace('from pipeline import *', '').replace('from selection import *', '')
    _code = _code.replace("if __name__ == '__main__':", 'if False:')
    exec(compile(_code, _f, 'exec'), globals())

# CELLULE R4-5 : stabilité des composantes CEEMDAN à une origine fixe quand des observations postérieures sont ajoutées
# Autonome (CPU, pas de GPU, pas de cache, pas de prérequis). Utilise EMD-signal (PyEMD) avec les mêmes réglages que le cache :
# M = 500, I = 100 (trials), epsilon = 0.005, graine 42, regroupement en 6 canaux fixes (règle de l'article).
# Pour chaque origine t : décomposition causale (fenêtre [t-499, t]) puis décompositions « étendues » dont le début reste fixe
# et la fin avance de d observations (fenêtre [t-499, t+d]). On compare la valeur des canaux AU TEMPS t.
import os, glob, subprocess, sys, time, numpy as np, pandas as pd
from joblib import Parallel, delayed
try:
    from PyEMD import CEEMDAN
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', 'EMD-signal', '-q'])
    from PyEMD import CEEMDAN

M, K_FIX = 500, 6
TARGETS_RUN = ['SWTI', 'FWTI']
N_ORIGINS = 30                      # origines réparties régulièrement sur toute la période
EXT = (1, 5, 10, 20)                # nombre d'observations postérieures ajoutées
OUT_CSV = os.path.join(RESULTS, 'appendix_r45_fixed_origin.csv')
OUT_RAW = os.path.join(RESULTS, 'appendix_r45_fixed_origin_raw.csv')

path = DATA_PATH
df = pd.read_csv(path, parse_dates=['DATE']).set_index('DATE').sort_index()
tr = df.loc['1997-01-01':'2011-12-31']
mu, sdv = tr.mean(), tr.std()
S = {t: ((df[t] - mu[t]) / sdv[t]).loc['1997-01-01':'2019-02-28'].values for t in TARGETS_RUN}

def to_fixed_channels(imfs, k_fix=K_FIX):
    K = imfs.shape[0]
    out = np.zeros((k_fix, imfs.shape[1]))
    keep = min(K - 1, k_fix - 1)
    out[:keep] = imfs[:keep]
    out[k_fix - 1] = imfs[keep:].sum(0)
    return out

def decompose(x, seed=42):
    c = CEEMDAN(trials=100, epsilon=0.005, seed=seed, parallel=False)
    c.noise_seed(seed)
    imfs = c(x)
    assert np.abs(imfs.sum(0) - x).max() < 1e-8
    return imfs.shape[0], to_fixed_channels(imfs)[:, M - 1]      # canaux à l'instant t (colonne M-1 : position de t)

def job(tgt, t, d):
    x = S[tgt][t - M + 1: t + d + 1]
    K, ch = decompose(x)
    return dict(cible=tgt, t=int(t), d=d, K=K, **{f'c{k+1}': float(ch[k]) for k in range(K_FIX)})

jobs = []
for tgt in TARGETS_RUN:
    n = len(S[tgt])
    origins = np.unique(np.linspace(M - 1, n - 1 - max(EXT), N_ORIGINS).astype(int))
    for t in origins:
        for d in (0,) + EXT:
            jobs.append((tgt, int(t), d))
print(len(jobs), 'décompositions à calculer', flush=True)
t0 = time.time()
res = Parallel(n_jobs=min(4, os.cpu_count()), verbose=5)(delayed(job)(*j) for j in jobs)
raw = pd.DataFrame(res)
raw.to_csv(OUT_RAW, index=False)
print(f'durée : {(time.time()-t0)/60:.1f} min')

# ---------- Analyse ----------
chs = [f'c{k+1}' for k in range(K_FIX)]
rows = []
for tgt in TARGETS_RUN:
    y = S[tgt]
    r0 = raw[(raw.cible == tgt) & (raw.d == 0)].set_index('t')
    for d in EXT:
        rd = raw[(raw.cible == tgt) & (raw.d == d)].set_index('t')
        ts = r0.index.intersection(rd.index)
        fut = np.array([y[t + d] - y[t] for t in ts])                 # variation future de prix (normalisée)
        rev = (rd.loc[ts, chs].values - r0.loc[ts, chs].values)       # révision de chaque canal à l'instant t
        sd_fut = np.sqrt(np.mean(fut ** 2))
        for k, c in enumerate(chs):
            rows.append(dict(cible=tgt, d=d, canal=k + 1, n_origines=len(ts),
                             rms_revision_rel=float(np.sqrt(np.mean(rev[:, k] ** 2)) / sd_fut),
                             corr_revision_variation_future=float(np.corrcoef(rev[:, k], fut)[0, 1]) if rev[:, k].std() > 0 else np.nan,
                             K_change_pct=float(100 * np.mean(rd.loc[ts, 'K'].values != r0.loc[ts, 'K'].values))))
        # part de la variation future « lisible » dans les révisions (régression linéaire, tous canaux)
        X = np.c_[np.ones(len(ts)), rev[:, :-1]]                       # le dernier canal est redondant (somme des canaux = prix)
        beta, *_ = np.linalg.lstsq(X, fut, rcond=None)
        r2 = 1 - np.sum((fut - X @ beta) ** 2) / np.sum((fut - fut.mean()) ** 2)
        rows.append(dict(cible=tgt, d=d, canal=0, n_origines=len(ts), rms_revision_rel=np.nan,
                         corr_revision_variation_future=float(np.sqrt(max(r2, 0))), K_change_pct=np.nan))
A = pd.DataFrame(rows)
A.to_csv(OUT_CSV, index=False)
pd.set_option('display.width', 200)
print('canal 0 = corrélation multiple (racine de R²) entre toutes les révisions et la variation future de prix')
print(A.round(3).to_string(index=False))
