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

# CELLULE R3 : analyse (sans GPU) : MAE relative à la marche aléatoire, test DM, comparaison à l'original
def avg_pred(path_fn, name, target, h, seeds=VAL_SEEDS):
    ps, ref = [], None
    for s in seeds:
        fn = f'{target}_{name}_h{h}_s{s}.npz'
        p = path_fn(fn)
        if p is None: return None
        z = np.load(p); ps.append(z['pt']); ref = z
    return np.mean(ps, axis=0), ref['yt'], ref['y0t'], ref['dates_t']

orig_path = lambda fn: ORIG.get(fn)
new_path  = lambda fn: (f'{R4_DIR}/{fn}' if os.path.exists(f'{R4_DIR}/{fn}') else None)

PAIR_ORIG = {'CEEMDAN-KPCA-GRU-noPC': 'CEEMDAN-KPCA-GRU', 'CEEMDAN-UMAP-GRU-noPC': 'CEEMDAN-UMAP-GRU',
             'GRU-KPCA-noPC': 'GRU-KPCA', 'GRU-UMAP-noPC': 'GRU-UMAP',
             'LSTM-KPCA-noPC': 'LSTM-KPCA', 'LSTM-UMAP-noPC': 'LSTM-UMAP',
             'GRU-exog7': 'GRU-brut', 'LSTM-exog7': 'LSTM-brut', 'GRU-exog5': 'GRU-brut', 'LSTM-exog5': 'LSTM-brut',
             'LSTM-exog7-delta': 'LSTM-brut', 'LSTM-exog5-delta': 'LSTM-brut'}
rows = []
for target in TARGETS:
    for h in (1, 5, 10):
        for name, _, _, _ in MODELS_R4:
            a = avg_pred(new_path, name, target, h)
            if a is None: continue
            pt, yt, y0, dts = a
            e, ep = np.abs(pt - yt), np.abs(y0 - yt)
            stat, p = dm_test(ep, e, h)                 # stat > 0 : le modèle est meilleur que la marche aléatoire
            row = dict(cible=target, h=h, modele=name, n=len(e),
                       rel_MAE_pct=100 * (e.mean() / ep.mean() - 1), MAE_usd=e.mean() * sd[target], DM=stat, p=p)
            o = avg_pred(orig_path, PAIR_ORIG[name], target, h)
            if o is not None:
                assert (o[3] == dts).all(), 'dates différentes'
                row['rel_MAE_orig_pct'] = 100 * (np.abs(o[0] - o[1]).mean() / ep.mean() - 1)
            rows.append(row)
R4T = pd.DataFrame(rows)
R4T['p_holm'] = np.nan
def _holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0
    for r_, i in enumerate(o):
        run = max(run, min(1.0, (m - r_) * p[i])); adj[i] = run
    return adj
if len(R4T): R4T['p_holm'] = _holm(R4T['p'].values)
pd.set_option('display.width', 200)
print(R4T.round(3).to_string(index=False))
R4T.to_csv(os.path.join(RESULTS, 'appendix_r4_nopc_exog.csv'), index=False)
