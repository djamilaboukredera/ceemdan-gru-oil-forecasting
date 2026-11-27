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

# CELLULE R3 (autonome, sans GPU) : à exécuter dans un NOUVEAU notebook (ou une session sans GPU)
# Entrées à attacher : sortie du commit R4 (dossier test_preds_r4), sortie de copy2 (dossier test_preds, 270 .npz),
# jeu de données data-oil.
import glob, os, numpy as np, pandas as pd
from scipy import stats

ORIG = {os.path.basename(p): p for p in glob.glob(f'{RESULTS}/test_preds/*.npz', recursive=True)}
NEW  = {os.path.basename(p): p for p in glob.glob(f'{RESULTS}/test_preds_r4/*.npz', recursive=True)}
NEW.update({os.path.basename(p): p for p in glob.glob(os.path.join(RESULTS, 'test_preds_r4/*.npz'))})
print(len(ORIG), 'fichiers d\'origine (270) |', len(NEW), 'fichiers R4 (216)')

df = pd.read_csv(DATA_PATH, parse_dates=['DATE']).set_index('DATE').sort_index()
sd = df.loc['1997-01-01':'2011-12-31', ['SWTI', 'FWTI']].std()

def dm_test(e1, e2, h):
    d = np.asarray(e1) - np.asarray(e2); n = len(d); dc = d - d.mean(); L = max(h - 1, 0)
    gam = [(dc[l:] * dc[:n - l]).sum() / n for l in range(L + 1)]
    var = gam[0] + 2 * sum((1 - l / (L + 1)) * gam[l] for l in range(1, L + 1))
    stat = d.mean() / np.sqrt(var / n)
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(stat), float(2 * (1 - stats.t.cdf(abs(stat), df=n - 1)))   # stat > 0 : modèle meilleur que la marche aléatoire

def avg_pred(D, name, target, h, seeds=(42, 0, 123)):
    ps, ref = [], None
    for s in seeds:
        fn = f'{target}_{name}_h{h}_s{s}.npz'
        if fn not in D: return None
        z = np.load(D[fn], allow_pickle=True); ps.append(z['pt']); ref = z
    return np.mean(ps, axis=0), ref['yt'], ref['y0t'], np.asarray(ref['dates_t']).astype(str)

PAIR_ORIG = {'CEEMDAN-KPCA-GRU-noPC': 'CEEMDAN-KPCA-GRU', 'CEEMDAN-UMAP-GRU-noPC': 'CEEMDAN-UMAP-GRU',
             'GRU-KPCA-noPC': 'GRU-KPCA', 'GRU-UMAP-noPC': 'GRU-UMAP',
             'LSTM-KPCA-noPC': 'LSTM-KPCA', 'LSTM-UMAP-noPC': 'LSTM-UMAP',
             'GRU-exog7': 'GRU-brut', 'LSTM-exog7': 'LSTM-brut', 'GRU-exog5': 'GRU-brut', 'LSTM-exog5': 'LSTM-brut',
             'LSTM-exog7-delta': 'LSTM-brut', 'LSTM-exog5-delta': 'LSTM-brut',
             'GRU-exog7-delta': 'GRU-brut', 'GRU-exog5-delta': 'GRU-brut'}
rows = []
for target in ('SWTI', 'FWTI'):
    for h in (1, 5, 10):
        for name, ref_name in PAIR_ORIG.items():
            a = avg_pred(NEW, name, target, h)
            if a is None: continue
            pt, yt, y0, dts = a
            e, ep = np.abs(pt - yt), np.abs(y0 - yt)
            stat, p = dm_test(ep, e, h)
            row = dict(cible=target, h=h, modele=name, n=len(e), rel_MAE_pct=100 * (e.mean() / ep.mean() - 1),
                       MAE_usd=e.mean() * sd[target], DM=stat, p=p)
            o = avg_pred(ORIG, ref_name, target, h)
            if o is not None:
                assert (o[3] == dts).all(), 'dates différentes'
                row['rel_MAE_ref_pct'] = 100 * (np.abs(o[0] - o[1]).mean() / ep.mean() - 1)
            rows.append(row)
T = pd.DataFrame(rows)
def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj
T['p_holm'] = holm(T['p'].values)
pd.set_option('display.width', 220); pd.set_option('display.max_rows', 500)
print(T.round(3).to_string(index=False))
T.to_csv(os.path.join(RESULTS, 'appendix_r4_nopc_exog.csv'), index=False)
