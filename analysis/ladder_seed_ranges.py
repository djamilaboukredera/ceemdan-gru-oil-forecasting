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

# CELLULE 2 (à ajouter après la cellule RMSE/Holm) : dispersion entre graines des étapes S0-S3, h = 1. Aucun entraînement.
import glob, os, re, numpy as np, pandas as pd

ROOT      = RESULTS
DATA_PATH = DATA_PATH
OUT       = RESULTS
SEEDS     = (42, 0, 123)
MODELS    = ['CEEMDAN-KPCA-GRU', 'CEEMDAN-UMAP-GRU', 'CEEMDAN-GRU', 'GRU-brut']
STAGES    = ['S0', 'S1', 'S2', 'S3']
H         = 1

d  = pd.read_csv(DATA_PATH, parse_dates=['DATE']).set_index('DATE').sort_index()
SD = d.loc['1997-01-01':'2011-12-31', ['SWTI', 'FWTI']].std()

files = {}
for p in glob.glob(f'{ROOT}/**/*.npz', recursive=True):
    files.setdefault(os.path.basename(p), p)                       # dédoublonnage par nom
print(len(files), 'fichiers .npz trouvés')

def fname(stage, tg, mod, s):
    if stage == 'S3' or (mod == 'GRU-brut' and stage == 'S1'):     # S3 = test_preds ; brut : S1 = S3
        return f'{tg}_{mod}_h{H}_s{s}.npz'
    if mod == 'GRU-brut':                                          # brut, S0 et S2 : arrêt sur le test
        return f'RAW_TESTMON_{tg}_{mod}_h{H}_s{s}.npz'
    return f'{stage}_{tg}_{mod}_h{H}_s{s}.npz'

rows, gaps, MISSING = [], [], []
for tg in ('SWTI', 'FWTI'):
    PER, ENS, ref = {}, {}, None
    for mod in MODELS:
        for st in STAGES:
            fns = [fname(st, tg, mod, s) for s in SEEDS]
            if not all(f in files for f in fns):
                MISSING.append((tg, mod, st)); continue
            Z = [np.load(files[f], allow_pickle=True) for f in fns]
            yt, y0, dt = Z[0]['yt'].astype(float), Z[0]['y0t'].astype(float), Z[0]['dates_t']
            for z in Z: assert np.array_equal(z['dates_t'], dt) and np.allclose(z['yt'], yt), (tg, mod, st)
            if ref is None: ref = (dt, yt, y0)
            assert np.array_equal(dt, ref[0]) and np.allclose(yt, ref[1]), f'échantillon différent {tg} {mod} {st}'
            rw = np.abs(y0 - yt).mean()
            P = np.array([z['pt'] for z in Z])
            per = np.array([np.abs(p - yt).mean() for p in P]) / rw
            ens = np.abs(P.mean(0) - yt).mean() / rw
            PER[(mod, st)], ENS[(mod, st)] = 100 * (per - 1), 100 * (ens - 1)   # % relatif à la marche aléatoire
            r = PER[(mod, st)]
            rows.append(dict(cible=tg, modele=mod, etape=st, n=len(yt),
                             rel_ens_pct=ENS[(mod, st)], rel_seed_moy_pct=r.mean(), rel_seed_ecart_type=r.std(ddof=1),
                             rel_seed_min_pct=r.min(), rel_seed_max_pct=r.max(), etendue_pts=r.max() - r.min(),
                             **{f'rel_s{s}_pct': r[i] for i, s in enumerate(SEEDS)}))
    # écarts entre étapes, appariés par graine (même graine, même échantillon)
    for mod in MODELS:
        for a, b in [('S0','S1'), ('S0','S2'), ('S1','S3'), ('S2','S3'), ('S0','S3')]:
            if (mod, a) in PER and (mod, b) in PER:
                dd = PER[(mod, a)] - PER[(mod, b)]                 # points de pourcentage ; > 0 : l'étape a est moins bonne
                spread = max(np.ptp(PER[(mod, a)]), np.ptp(PER[(mod, b)]))
                gaps.append(dict(cible=tg, modele=mod, comparaison=f'{a} - {b}',
                                 ecart_ens_pts=ENS[(mod, a)] - ENS[(mod, b)], ecart_moy_graines_pts=dd.mean(),
                                 ecart_min_pts=dd.min(), ecart_max_pts=dd.max(),
                                 meme_signe_3_graines=bool(np.all(dd > 0) or np.all(dd < 0)),
                                 etendue_graines_max_pts=spread,
                                 ecart_inferieur_a_etendue=bool(abs(ENS[(mod, a)] - ENS[(mod, b)]) < spread)))

R, G = pd.DataFrame(rows).round(2), pd.DataFrame(gaps).round(2)
R.to_csv(f'{OUT}/appendix_ladder_seeds.csv', index=False)
G.to_csv(f'{OUT}/appendix_ladder_gaps.csv', index=False)
if MISSING: print('ABSENTS (tg, modele, etape) :', MISSING)
pd.set_option('display.width', 250, 'display.max_columns', 30)
print('\n== MAE relative à la marche aléatoire (%), par graine, h = 1 ==')
print(R.drop(columns=['n']).to_string(index=False))
print('\n== Écarts entre étapes (points), appariés par graine ==')
print(G.to_string(index=False))
print(f"\nÉcarts plus petits que l'étendue entre graines : {int(G.ecart_inferieur_a_etendue.sum())} sur {len(G)}")
print(f"Écarts de même signe pour les 3 graines        : {int(G.meme_signe_3_graines.sum())} sur {len(G)}")
