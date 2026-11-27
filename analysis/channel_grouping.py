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

# CELLULE R4-4 : règle de regroupement alternative des composantes CEEMDAN (modèle CEEMDAN-GRU, sans variables exogènes)
# Prérequis : cellules 1, 2, 3, 4, 5, 14, 15 et 18 du notebook d'origine exécutées avant (GPU activé).
# Le cache (52 fichiers *_M500_*.pkl) contient déjà les IMF à nombre variable : la CEEMDAN n'est PAS recalculée.
# Règle A (article)    : 5 premières composantes + 6e canal = somme du reste, résidu inclus (K_FIX = 6).
# Règle B (alternative): 3 IMF haute fréquence + canal « intermédiaire » (somme des IMF 4..K-1) + résidu séparé (K_FIX = 5).
#                        Le résidu et la tendance tombent toujours dans le même canal ; aucun canal n'est vide.
# Partie 1 : diagnostic de comparabilité des canaux (sans entraînement). Partie 2 : réentraînement CEEMDAN-GRU règle B.
import os, glob, json, time, numpy as np, pandas as pd

R44_DIR = os.path.join(RESULTS, 'test_preds_r44')
OUT_CSV = os.path.join(RESULTS, 'appendix_r44_grouping.csv')
OUT_DIAG = os.path.join(RESULTS, 'appendix_r44_channel_diag.csv')
os.makedirs(R44_DIR, exist_ok=True)
TARGETS_RUN = ['SWTI', 'FWTI']
H_LIST = (1, 5, 10)
SEEDS = (42, 0, 123)

def to_channels_B(imfs):
    """3 IMF haute fréquence, somme des IMF intermédiaires, résidu (dernière ligne du tableau)."""
    K = imfs.shape[0]                       # K >= 5 dans les données
    out = np.zeros((5, imfs.shape[1]))
    out[:3] = imfs[:3]
    out[3] = imfs[3:K - 1].sum(0)
    out[4] = imfs[K - 1]
    return out

# ---------- Partie 1 : diagnostic (période dominante par canal, selon K) ----------
def mean_period(x):
    """Période moyenne (en jours) estimée par le nombre de passages par zéro sur la fenêtre."""
    s = np.sign(x - x.mean())
    zc = np.sum(s[1:] * s[:-1] < 0)
    return np.inf if zc == 0 else 2.0 * len(x) / zc

diag = []
IMFS = {}
for tgt in TARGETS_RUN:
    s_full = pd.concat([norm[k][tgt] for k in ('train', 'val', 'test')])
    origins, imfs = load_cache(tgt, len(s_full))
    IMFS[tgt] = imfs
    Ks = np.array([a.shape[0] for a in imfs])
    for K in np.unique(Ks):
        sel = [a for a in imfs if a.shape[0] == K]
        sel = sel[::max(1, len(sel) // 300)]                    # sous-échantillon de 300 fenêtres par K
        for name, fn, kk in (('A', lambda a: to_fixed_channels(a, K_FIX), K_FIX), ('B', to_channels_B, 5)):
            per = np.array([[mean_period(c) for c in fn(a)] for a in sel])
            per = np.where(np.isinf(per), np.nan, per)
            for j in range(kk):
                diag.append(dict(cible=tgt, K=int(K), n_fenetres=int((Ks == K).sum()), regle=name, canal=j + 1,
                                 periode_mediane=float(np.nanmedian(per[:, j])) if np.isfinite(per[:, j]).any() else np.nan,
                                 part_canal_nul=float(np.mean([np.allclose(fn(a)[j], 0) for a in sel]))))
D = pd.DataFrame(diag)
D.to_csv(OUT_DIAG, index=False)
pd.set_option('display.width', 200)
print(D.round(1).to_string(index=False))

# ---------- Partie 2 : CEEMDAN-GRU avec la règle B (validation pour les arrêts, test non lu pour la sélection) ----------
CH_A, K_A = dict(CH), K_FIX
CH_B = {tgt: np.stack([to_channels_B(a) for a in IMFS[tgt]]) for tgt in TARGETS_RUN}
for tgt in TARGETS_RUN:
    s_full = pd.concat([norm[k][tgt] for k in ('train', 'val', 'test')])
    origins, _ = load_cache(tgt, len(s_full))
    win = np.stack([s_full.values[t - L_MAX + 1: t + 1] for t in origins])
    assert np.abs(CH_B[tgt][:, :, -L_MAX:].sum(1) - win).max() < 1e-8, 'reconstruction règle B incorrecte'
print('règle B : reconstruction exacte vérifiée')

rows = []
done = {os.path.basename(p) for p in glob.glob(f'{R44_DIR}/*.npz')}
try:
    CH.update(CH_B)
    K_FIX = 5                                  # utilisé par build_samples_comp et predict_comp
    for tgt in TARGETS_RUN:
        for h in H_LIST:
            cfg = SEL[('comp', 'none', h)]      # même fenêtre L et même delta que la règle A (sélection sur SWTI)
            for seed in SEEDS:
                fn = f'{tgt}_CEEMDAN-GRU-B_h{h}_s{seed}.npz'
                if fn in done:
                    continue
                r = predict_comp(tgt, None, cfg['L'], h, seed, delta=cfg['delta'])
                np.savez_compressed(f'{R44_DIR}/{fn}', pv=r['pv'], pt=r['pt'], yv=r['yv'], yt=r['yt'],
                                    y0v=r['y0v'], y0t=r['y0t'], dates_t=r['dates_t'])
                print(fn, 'val_mae', round(r['val_mae'], 4), 'test_mae', round(r['test_mae'], 4),
                      'time', round(r['time']), flush=True)
finally:
    CH.clear(); CH.update(CH_A); K_FIX = K_A          # restauration de la règle A quoi qu'il arrive
assert K_FIX == 6

# ---------- Partie 3 : comparaison avec la règle A (prédictions déjà publiées) et avec la marche aléatoire ----------
ORIG = {os.path.basename(p): p for p in glob.glob(f'{RESULTS}/test_preds/*.npz', recursive=True)}
NEW = {os.path.basename(p): p for p in glob.glob(f'{R44_DIR}/*.npz')}

def mean_pred(files):
    ps = [np.load(p, allow_pickle=True) for p in files]
    return np.mean([d['pt'] for d in ps], axis=0), ps[0]['yt'], ps[0]['y0t']

res = []
for tgt in TARGETS_RUN:
    for h in H_LIST:
        fa = [ORIG[f'{tgt}_CEEMDAN-GRU_h{h}_s{s}.npz'] for s in SEEDS]
        fb = [NEW[f'{tgt}_CEEMDAN-GRU-B_h{h}_s{s}.npz'] for s in SEEDS]
        pa, y, y0 = mean_pred(fa)
        pb, yb, _ = mean_pred(fb)
        assert np.allclose(y, yb)
        e_rw, ea, eb = np.abs(y0 - y), np.abs(pa - y), np.abs(pb - y)
        sA, pA = dm_test(e_rw, ea, h)          # > 0 : modèle meilleur que la marche aléatoire
        sB, pB = dm_test(e_rw, eb, h)
        sAB, pAB = dm_test(ea, eb, h)          # > 0 : règle B meilleure que règle A
        res.append(dict(cible=tgt, h=h, n=len(y), relMAE_A=100 * (ea.mean() / e_rw.mean() - 1), p_A_vs_RW=pA,
                        relMAE_B=100 * (eb.mean() / e_rw.mean() - 1), p_B_vs_RW=pB,
                        diff_B_vs_A_pct=100 * (eb.mean() / ea.mean() - 1), p_B_vs_A=pAB,
                        MAE_A_usd=ea.mean() * sd[tgt], MAE_B_usd=eb.mean() * sd[tgt]))
R = pd.DataFrame(res)
R.to_csv(OUT_CSV, index=False)
print(R.round(3).to_string(index=False))
