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

# CELLULE R5 : sensibilité de gamma (KPCA) et du nombre de voisins (UMAP), sur la VALIDATION seule (SWTI)
# Prérequis : cellules 1, 2, 3, 4, 5, 14, 15 et 18 du notebook d'origine exécutées avant (GPU activé).
# Aucun résultat de test n'est lu ni calculé ici : fit_validate_raw n'utilise que les blocs train et validation.
from sklearn.decomposition import KernelPCA
from sklearn.preprocessing import RobustScaler
import umap

TARGET = 'SWTI'
GAMMAS = [0.001, 0.01, 0.1]          # 0.01 = valeur retenue
NEIGHBORS = [5, 10, 20]              # 10   = valeur retenue
H_LIST = (1, 5, 10)
SEEDS = VAL_SEEDS                    # (42, 0, 123)
OUT_CSV = os.path.join(RESULTS, 'appendix_sensitivity_val.csv')

def frames(arrs, prefix):
    return {k: pd.DataFrame(a, index=norm[k].index, columns=[f'{prefix}_{i+1}' for i in range(N_COMP)])
            for k, a in arrs.items()}

def register(key, d):
    EXOG[key] = d
    EXOG_FULL[key] = pd.concat([d[k] for k in ('train', 'val', 'test')])

Xs = {k: v[FEATURES].values for k, v in norm.items()}
for g in GAMMAS:                      # KPCA ajusté sur le train seul
    m = KernelPCA(n_components=N_COMP, kernel='rbf', gamma=g, alpha=0.1)
    a = {'train': m.fit_transform(Xs['train'])}
    a['val'], a['test'] = m.transform(Xs['val']), m.transform(Xs['test'])
    register(f'KPCA_g{g}', frames(a, 'KPCA'))
for nn in NEIGHBORS:                  # UMAP ajusté sur le train seul, mise à l'échelle robuste sur le train seul
    red = umap.UMAP(n_components=N_COMP, n_neighbors=nn, min_dist=0.1, random_state=42, transform_seed=42)
    a = {'train': red.fit_transform(Xs['train'])}
    a['val'], a['test'] = red.transform(Xs['val']), red.transform(Xs['test'])
    sc_ = RobustScaler().fit(a['train'])
    register(f'UMAP_n{nn}', frames({k: sc_.transform(v) for k, v in a.items()}, 'UMAP'))

rows = []
for kind_red, keys in (('KPCA', [f'KPCA_g{g}' for g in GAMMAS]), ('UMAP', [f'UMAP_n{n}' for n in NEIGHBORS])):
    for h in H_LIST:
        cfg = SEL[('raw', f'GRU|{kind_red}', h)]          # L et delta déjà sélectionnés pour ce modèle
        for key in keys:
            for seed in SEEDS:
                r = fit_validate_raw(TARGET, 'GRU', key, cfg['L'], h, seed, cfg['delta'])
                rows.append(dict(reduction=kind_red, parametre=key, h=h, seed=seed, L=cfg['L'], delta=cfg['delta'],
                                 val_mae=r['val_mae'], persist_val=r['persist'], n_val=r['n_val'],
                                 best_epoch=r['best_epoch'], time=r['time']))
                print({k: rows[-1][k] for k in ('parametre', 'h', 'seed', 'val_mae', 'persist_val', 'time')}, flush=True)
                pd.DataFrame(rows).to_csv(OUT_CSV, index=False)      # sauvegarde à chaque run

R = pd.DataFrame(rows)
S = (R.groupby(['reduction', 'parametre', 'h']).agg(val_mae=('val_mae', 'mean'), sd=('val_mae', 'std'),
                                                      persist=('persist_val', 'mean')).reset_index())
S['rel_persist_pct'] = 100 * (S['val_mae'] / S['persist'] - 1)
S['val_mae_usd'] = S['val_mae'] * sd[TARGET]
pd.set_option('display.width', 200)
print(S.round(4).to_string(index=False))
S.to_csv(os.path.join(RESULTS, 'appendix_sensitivity_val_summary.csv'), index=False)
