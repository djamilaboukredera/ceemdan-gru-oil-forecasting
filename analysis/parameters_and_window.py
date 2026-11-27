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

# CELLULE R4-8 : (a) nombre de paramètres des réseaux ; (b) sensibilité à la longueur de la fenêtre de décomposition M (validation seule)
# Prérequis : cellules 1, 2, 3, 4, 5, 14, 15 et 18 du notebook d'origine exécutées avant (GPU activé).
# (a) prend quelques secondes. (b) est long : redécomposition de toutes les origines pour chaque M (CPU), puis 9 entraînements par M (GPU).
# (b) ne lit AUCUN résultat de test : seuls les blocs train et validation sont utilisés (le bloc de validation 2012-2014 est le même pour tous les M).
import os, glob, pickle, time, numpy as np, pandas as pd

# ---------------- RÉGLAGES (à modifier ici uniquement) ----------------
RUN_WINDOW_SENS = False              # False : seulement (a), quelques minutes. True : ajoute (b), environ 1 h 15 pour M_LIST = [250]
M_LIST = [250]                       # ajouter 750 seulement si nécessaire (environ 1 h 30 de plus)

# ---------------- (a) nombre de paramètres ----------------
rows = []
for name, n_feat, kind in (('GRU brut (prix seul)', 1, 'raw'), ('LSTM brut (prix seul)', 1, 'rawL'), ('GRU + réduction (prix + 3 composantes)', 4, 'raw'),
                           ('CEEMDAN-GRU, un réseau par canal (prix seul)', 1, 'comp'),
                           ('CEEMDAN-KPCA/UMAP-GRU, un réseau par canal (canal + 3 composantes)', 4, 'comp')):
    if kind in ('raw', 'rawL'):
        m = build_rnn('LSTM' if kind == 'rawL' else 'GRU', 80, n_feat)
        n_net, n_total = m.count_params(), m.count_params()
        n_nets = 1
    else:
        m = build_gru(80, n_feat)
        n_net, n_nets = m.count_params(), K_FIX
        n_total = n_net * n_nets
    rows.append(dict(modele=name, parametres_par_reseau=n_net, nb_reseaux=n_nets, parametres_total=n_total))
    tf.keras.backend.clear_session()
P = pd.DataFrame(rows)
print(P.to_string(index=False))
P.to_csv(os.path.join(RESULTS, 'appendix_r48_params.csv'), index=False)

# ---------------- (b) sensibilité à la fenêtre M (validation seule, SWTI, CEEMDAN-GRU sans variables exogènes) ----------------
# M = 500 (article) est déjà dans SEL[('comp','none',h)]['val_mae']
TARGET = 'SWTI'
H_LIST = (1, 5, 10)
SEEDS = (42, 0, 123)
CHUNK = 200
OUT_CSV = os.path.join(RESULTS, 'appendix_r48_window_val.csv')

if RUN_WINDOW_SENS:
    from joblib import Parallel, delayed
    try:
        from PyEMD import CEEMDAN
    except ImportError:
        import subprocess, sys
        subprocess.run([sys.executable, '-m', 'pip', 'install', 'EMD-signal', '-q'])
        from PyEMD import CEEMDAN

    def ceemdan_window(x, seed=42, trials=100, epsilon=0.005):
        c = CEEMDAN(trials=trials, epsilon=epsilon, seed=seed, parallel=False)
        c.noise_seed(seed)
        imfs = c(x)
        assert np.abs(imfs.sum(0) - x).max() < 1e-8
        return imfs[:, -L_MAX:].copy()

    s_full = pd.concat([norm[k][TARGET] for k in ('train', 'val', 'test')])
    sv = s_full.values
    M_ORIG, CH_ORIG, SPLIT_ORIG, DATES_ORIG = M, dict(CH), dict(SPLIT), dict(DATES)
    rows = []
    try:
        for Mx in M_LIST:
            cache = os.path.join(RESULTS, f'ceemdan_M{Mx}'); os.makedirs(cache, exist_ok=True)
            origins = np.arange(Mx - 1, len(sv))
            t0 = time.time()
            for c0 in range(0, len(origins), CHUNK):                    # reprise possible après interruption
                f = f'{cache}/{TARGET}_M{Mx}_{c0:05d}.pkl'
                if os.path.exists(f):
                    continue
                idx = origins[c0:c0 + CHUNK]
                out = Parallel(n_jobs=min(4, os.cpu_count()))(delayed(ceemdan_window)(sv[t - Mx + 1: t + 1]) for t in idx)
                with open(f, 'wb') as fh:
                    pickle.dump({'origins': idx, 'imfs': out}, fh)
                print(f'M={Mx} | {c0 + len(idx):>5}/{len(origins)} origines | {(time.time()-t0)/60:6.1f} min', flush=True)
            imfs = []
            for f in sorted(glob.glob(f'{cache}/{TARGET}_M{Mx}_*.pkl')):
                with open(f, 'rb') as fh:
                    imfs += pickle.load(fh)['imfs']
            assert len(imfs) == len(origins)
            # --- bascule des variables globales vers la fenêtre Mx (restaurées dans le finally) ---
            M = Mx
            CH[TARGET] = np.stack([to_fixed_channels(a, K_FIX) for a in imfs])
            DATES[TARGET] = s_full.index[origins]
            SPLIT[TARGET] = np.where(DATES[TARGET] <= '2011-12-31', 'train',
                                     np.where(DATES[TARGET] <= '2014-12-31', 'val', 'test'))
            err = np.abs(CH[TARGET].sum(1) - np.stack([sv[t - L_MAX + 1: t + 1] for t in origins])).max()
            print(f'M={Mx} | reconstruction {err:.1e} | origines', {k: int((SPLIT[TARGET] == k).sum()) for k in ('train', 'val', 'test')})
            for h in H_LIST:
                cfg = SEL[('comp', 'none', h)]                          # même L et même delta que pour M = 500
                for seed in SEEDS:
                    r = fit_validate_comp(TARGET, None, cfg['L'], h, seed, delta=cfg['delta'])
                    rows.append(dict(M=Mx, h=h, seed=seed, L=cfg['L'], val_mae=r['val_mae'], time=r['time']))
                    print(rows[-1], flush=True)
                    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    finally:
        M = M_ORIG
        CH.clear(); CH.update(CH_ORIG); SPLIT.clear(); SPLIT.update(SPLIT_ORIG); DATES.clear(); DATES.update(DATES_ORIG)
    assert M == 500

    R = pd.DataFrame(rows)
    S = R.groupby(['M', 'h']).agg(val_mae=('val_mae', 'mean'), sd=('val_mae', 'std')).reset_index()
    base = []
    for h in H_LIST:                                                    # M = 500 : valeurs de l'article (moyenne des 3 graines)
        base.append(dict(M=500, h=h, val_mae=SEL[('comp', 'none', h)]['val_mae'], sd=np.nan))
    S = pd.concat([pd.DataFrame(base), S]).sort_values(['h', 'M']).reset_index(drop=True)
    pers = {h: float(np.mean(np.abs(build_samples(TARGET, None, 80, h)['val']['y'] - build_samples(TARGET, None, 80, h)['val']['y_origin']))) for h in H_LIST}
    S['persist'] = S['h'].map(pers)
    S['rel_persist_pct'] = 100 * (S['val_mae'] / S['persist'] - 1)
    S['val_mae_usd'] = S['val_mae'] * sd[TARGET]
    pd.set_option('display.width', 200)
    print(S.round(4).to_string(index=False))
    S.to_csv(os.path.join(RESULTS, 'appendix_r48_window_val_summary.csv'), index=False)
