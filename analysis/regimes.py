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

# CELLULE 3 : le résultat négatif persiste-t-il en régime plus volatil ? Aucun entraînement.
# (a) sous-périodes contiguës du bloc de test, avec test DM ; (b) terciles de volatilité récente (descriptif) ; (c) bloc de validation (inclut la chute de 2014).
import glob, os, re, numpy as np, pandas as pd
from scipy import stats

ROOT      = RESULTS
DATA_PATH = DATA_PATH
OUT       = RESULTS
SEEDS     = (42, 0, 123)
MAIN = ['GRU-brut','GRU-KPCA','GRU-UMAP','LSTM-brut','LSTM-KPCA','LSTM-UMAP',
        'CEEMDAN-GRU','CEEMDAN-KPCA-GRU','CEEMDAN-UMAP-GRU']
SPLIT_DATE = '2016-12-31'          # test : 2015-2016 (volatil, inclut les creux de 2016) | 2017-fév. 2019 (calme)
VOL_WIN = 60                       # fenêtre de la volatilité récente (jours ouvrés)

def dm_test(e1, e2, h):
    d = np.asarray(e1, float) - np.asarray(e2, float); n = len(d); dc = d - d.mean(); L = max(h - 1, 0)
    gam = [(dc[l:] * dc[:n - l]).sum() / n for l in range(L + 1)]
    var = gam[0] + 2 * sum((1 - l / (L + 1)) * gam[l] for l in range(1, L + 1))
    stat = d.mean() / np.sqrt(var / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(stat), float(2 * (1 - stats.t.cdf(abs(stat), df=n - 1)))

d = pd.read_csv(DATA_PATH, parse_dates=['DATE']).set_index('DATE').sort_index()
SD = d.loc['1997-01-01':'2011-12-31', ['SWTI', 'FWTI']].std()
files = {}
for p in glob.glob(f'{ROOT}/**/*.npz', recursive=True): files.setdefault(os.path.basename(p), p)
pat = re.compile(r'^(SWTI|FWTI)_(.+)_h(\d+)_s(\d+)\.npz$')
idx = {}
for fn, p in files.items():
    m = pat.match(fn)
    if m and m.group(2) in MAIN and int(m.group(4)) in SEEDS: idx[(m.group(1), m.group(2), int(m.group(3)), int(m.group(4)))] = p

# volatilité récente connue à l'origine : écart-type des variations quotidiennes sur VOL_WIN jours (en dollars)
VOL = {tg: d[tg].diff().rolling(VOL_WIN).std() for tg in ('SWTI', 'FWTI')}
VOL_TRAIN = {tg: float(d[tg].diff().loc['1997-01-01':'2011-12-31'].std()) for tg in ('SWTI', 'FWTI')}

def origin_dates(tg, target_dates, h):
    pos = d.index.get_indexer(pd.to_datetime(target_dates)); assert (pos >= 0).all()
    return d.index[pos - h]

rows, MISSING = [], []
for tg in ('SWTI', 'FWTI'):
    for h in (1, 5, 10):
        for mod in MAIN:
            fns = [idx.get((tg, mod, h, s)) for s in SEEDS]
            if any(f is None for f in fns): MISSING.append((tg, mod, h)); continue
            Z = [np.load(f, allow_pickle=True) for f in fns]
            yt, y0, dt = Z[0]['yt'].astype(float), Z[0]['y0t'].astype(float), pd.to_datetime(Z[0]['dates_t'])
            pt = np.mean([z['pt'] for z in Z], axis=0)
            yv, y0v = Z[0]['yv'].astype(float), Z[0]['y0v'].astype(float); pv = np.mean([z['pv'] for z in Z], axis=0)
            e, ep = np.abs(pt - yt), np.abs(y0 - yt)
            vol_o = VOL[tg].reindex(origin_dates(tg, dt, h)).values          # volatilité à l'origine
            def add(label, mask, test=True, vol=None, **extra):
                if mask.sum() < 30: return
                r = dict(cible=tg, h=h, modele=mod, periode=label, n=int(mask.sum()),
                         rel_MAE_pct=100 * (e[mask].mean() / ep[mask].mean() - 1),
                         vol_moy_usd=float(np.nanmean(vol_o[mask])) if vol is None else vol, **extra)
                if test:
                    s_, p_ = dm_test(ep[mask], e[mask], h); r['DM'], r['p'] = s_, p_
                rows.append(r)
            add('test complet', np.ones(len(dt), bool))
            add('test 2015-2016', np.asarray(dt <= SPLIT_DATE))
            add('test 2017-2019', np.asarray(dt > SPLIT_DATE))
            q1, q2 = np.nanpercentile(vol_o, [100 / 3, 200 / 3])
            add('tercile vol. basse', vol_o <= q1, test=False)
            add('tercile vol. moyenne', (vol_o > q1) & (vol_o <= q2), test=False)
            add('tercile vol. haute', vol_o > q2, test=False)
            ev, epv = np.abs(pv - yv), np.abs(y0v - yv)                       # validation (utilisée pour la sélection : favorable aux modèles)
            rows.append(dict(cible=tg, h=h, modele=mod, periode='validation 2012-2014 (sélection)', n=len(yv),
                             rel_MAE_pct=100 * (ev.mean() / epv.mean() - 1), vol_moy_usd=np.nan))

R = pd.DataFrame(rows)
R.to_csv(f'{OUT}/appendix_regimes.csv', index=False)
if MISSING: print('ABSENTS :', MISSING)
print('Écart-type des variations quotidiennes, bloc d\'entraînement ($) :', {k: round(v, 3) for k, v in VOL_TRAIN.items()})
V = R.groupby(['cible', 'periode']).vol_moy_usd.mean().round(3)
print('\nVolatilité récente moyenne à l\'origine ($) :'); print(V.to_string())
pd.set_option('display.width', 250, 'display.max_columns', 30, 'display.max_rows', 500)
for tg in ('SWTI', 'FWTI'):
    for h in (1, 5, 10):
        P = R[(R.cible == tg) & (R.h == h)].pivot(index='modele', columns='periode', values='rel_MAE_pct').reindex(MAIN).round(1)
        print(f'\n== {tg}, h={h} : MAE relative à la marche aléatoire (%) =='); print(P.to_string())
pc = R[R.periode.isin(['test 2015-2016', 'test 2017-2019']) & R.modele.str.startswith('CEEMDAN')]
print('\nCEEMDAN (18 configurations x 2 sous-périodes) : pire que la marche aléatoire dans', int((pc.rel_MAE_pct > 0).sum()), 'cas sur', len(pc),
      '| p < 0,05 dans', int((pc.p < 0.05).sum()), 'cas')
nb = R[R.periode.isin(['test 2015-2016', 'test 2017-2019']) & ~R.modele.str.startswith('CEEMDAN')]
print('Autres modèles : significativement meilleurs que la marche aléatoire (DM, p<0,05, rel<0) dans', int(((nb.rel_MAE_pct < 0) & (nb.p < 0.05)).sum()), 'cas sur', len(nb))
