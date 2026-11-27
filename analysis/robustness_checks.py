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

# =============================================================================
# R4-2 (sans PRO/COM) et R4-7 (références avec variables exogènes non réduites)
# Notebook : copie de fork-of-fork-of-pipelinecomplet3seedver1-copy2 ("r4-experiments")
# Ordre d'exécution : cellules 1, 2, 3, 4, 5, 14, 15, 18 (et 19 si elle existe) du notebook d'origine,
# puis les cellules R0 à R4 ci-dessous. Ne PAS exécuter 22-29 (échelle des fuites) ni 30 (phase 2).
# Entrées à attacher : jeu de données data-oil ; notebook 'fork-of-pipelinecomplet3seedver1-copy'
# (cache + jsonl de validation) ; sortie de copy2 (test_preds, 270 fichiers .npz).
# =============================================================================


# CELLULE R0 : versions et test de régression (à exécuter EN PREMIER)
import platform
print('python', platform.python_version(), '| TF', tf.__version__, '| numpy', np.__version__,
      '| pandas', pd.__version__, '| sklearn', sklearn.__version__, '| umap', umap.__version__)
print('GPU :', [g.name for g in tf.config.list_logical_devices('GPU')])

ORIG = {os.path.basename(p): p for p in glob.glob(f'{RESULTS}/test_preds/*.npz', recursive=True)}
print(len(ORIG), 'fichiers de prévisions d\'origine (attendu 270)')

def regress(target, name, fam, key, h, seed):
    cfg = SEL[(fam, key, h)]
    red = None if cfg['reduc'] == 'none' else cfg['reduc']
    if fam == 'comp':
        r = predict_comp(target, red, cfg['L'], h, seed, delta=True)
    else:
        r = predict_raw(target, cfg['kind'], red, cfg['L'], h, seed, cfg['delta'])
    fn = f'{target}_{name}_h{h}_s{seed}.npz'
    old = np.load(ORIG[fn])
    d = np.abs(r['pt'] - old['pt']).max()
    print(f'{fn:<40} écart max sur le test (unités normalisées) : {d:.2e} '
          f'| MAE test nouveau {r["test_mae"]:.6f} ancien {np.mean(np.abs(old["pt"] - old["yt"])):.6f}')
    return d

REG = [('SWTI', 'GRU-brut', 'raw', 'GRU|none', 1, 42),
       ('SWTI', 'GRU-UMAP', 'raw', 'GRU|UMAP', 1, 42)]
# décommentez pour un contrôle complet (plus long) d'un modèle CEEMDAN :
# REG.append(('SWTI', 'CEEMDAN-UMAP-GRU', 'comp', 'UMAP', 1, 42))
for a in REG:
    regress(*a)
# Attendu : écart de l'ordre de 1e-6 ou nul. Si l'écart dépasse 1e-3, NE PAS lancer R2 : l'environnement
# (version de TensorFlow, GPU) diffère de celui des résultats publiés.


# CELLULE R1 : jeux d'entrées exogènes alternatifs (sans PRO/COM ; non réduits)
from sklearn.decomposition import KernelPCA
from sklearn.preprocessing import RobustScaler

FEATURES5 = ['GAS', 'RDL', 'RUB', 'GOLD', 'SIL']     # sans PRO ni COM
assert set(FEATURES) - set(FEATURES5) == {'PRO', 'COM'}

def to_frames(arrs, cols):
    return {k: pd.DataFrame(a, index=norm[k].index, columns=cols) for k, a in arrs.items()}

def reduce_features(feats):
    Xs = {k: v[feats].values for k, v in norm.items()}
    kp_ = KernelPCA(n_components=N_COMP, kernel='rbf', gamma=0.01, alpha=0.1)
    kp_a = {'train': kp_.fit_transform(Xs['train'])}
    kp_a['val'], kp_a['test'] = kp_.transform(Xs['val']), kp_.transform(Xs['test'])
    red = umap.UMAP(n_components=N_COMP, n_neighbors=10, min_dist=0.1, random_state=42, transform_seed=42)
    um_a = {'train': red.fit_transform(Xs['train'])}
    um_a['val'], um_a['test'] = red.transform(Xs['val']), red.transform(Xs['test'])
    sc_ = RobustScaler().fit(um_a['train'])
    um_a = {k: sc_.transform(a) for k, a in um_a.items()}
    return (to_frames(kp_a, [f'KPCA_{i+1}' for i in range(N_COMP)]),
            to_frames(um_a, [f'UMAP_{i+1}' for i in range(N_COMP)]))

kp5, um5 = reduce_features(FEATURES5)
EXOG_R4 = {'KPCA5': kp5, 'UMAP5': um5,
           'RAW7': {k: v[FEATURES].copy() for k, v in norm.items()},       # 7 variables, non réduites
           'RAW5': {k: v[FEATURES5].copy() for k, v in norm.items()}}      # 5 variables, non réduites
for r, d in EXOG_R4.items():
    EXOG[r] = d
    EXOG_FULL[r] = pd.concat([d[k] for k in ('train', 'val', 'test')])
    assert all(EXOG_FULL[r].index == FULL_Y['SWTI'].index)
    print(r, {k: v.shape for k, v in d.items()})
# Contrôle : les jeux d'origine ne doivent pas avoir changé
print('KPCA d\'origine :', EXOG_FULL['KPCA'].shape, '| UMAP d\'origine :', EXOG_FULL['UMAP'].shape)


# CELLULE R2 : lanceur (reprise automatique). Commencer par PILOT = True.
PILOT = True          # True : SWTI, h=1, graine 42, pour mesurer le temps ; puis False pour tout lancer
R4_DIR = os.path.join(RESULTS, 'test_preds_r4')
R4_RES = os.path.join(RESULTS, 'test_results_r4.jsonl')
os.makedirs(R4_DIR, exist_ok=True)

#          nom du modèle         famille  clé SEL (L, delta reprises)  entrées exogènes
MODELS_R4 = [('CEEMDAN-KPCA-GRU-noPC', 'comp', 'KPCA',     'KPCA5'),
             ('CEEMDAN-UMAP-GRU-noPC', 'comp', 'UMAP',     'UMAP5'),
             ('GRU-KPCA-noPC',         'raw',  'GRU|KPCA', 'KPCA5'),
             ('GRU-UMAP-noPC',         'raw',  'GRU|UMAP', 'UMAP5'),
             ('LSTM-KPCA-noPC',        'raw',  'LSTM|KPCA', 'KPCA5'),
             ('LSTM-UMAP-noPC',        'raw',  'LSTM|UMAP', 'UMAP5'),
             ('GRU-exog7',             'raw',  'GRU|none', 'RAW7'),
             ('LSTM-exog7',            'raw',  'LSTM|none', 'RAW7'),
             ('GRU-exog5',             'raw',  'GRU|none', 'RAW5'),
             ('LSTM-exog5',            'raw',  'LSTM|none', 'RAW5')]

TG_R, H_R, SEEDS_R = (['SWTI'], (1,), (42,)) if PILOT else (['SWTI', 'FWTI'], (1, 5, 10), VAL_SEEDS)
for target in TG_R:
    for h in H_R:
        for name, fam, key, exk in MODELS_R4:
            cfg = SEL[(fam, key, h)]
            for seed in SEEDS_R:
                fn = f'{target}_{name}_h{h}_s{seed}.npz'
                if os.path.exists(f'{R4_DIR}/{fn}'):
                    continue
                try:
                    if fam == 'comp':
                        r = predict_comp(target, exk, cfg['L'], h, seed, delta=True)
                    else:
                        r = predict_raw(target, cfg['kind'], exk, cfg['L'], h, seed, cfg['delta'])
                except Exception as e:
                    print('ECHEC', target, name, h, seed, repr(e)[:200]); tf.keras.backend.clear_session(); continue
                np.savez_compressed(f'{R4_DIR}/{fn}', pv=r['pv'], pt=r['pt'], yv=r['yv'], yt=r['yt'],
                                    y0v=r['y0v'], y0t=r['y0t'], dates_t=r['dates_t'])
                row = dict(target=target, model=name, h=h, seed=seed, L=cfg['L'], exog=exk, delta=bool(cfg['delta']),
                           val_mae=r['val_mae'], test_mae=r['test_mae'], best_epochs=r['best_epochs'], time=r['time'])
                with open(R4_RES, 'a') as f:
                    f.write(json.dumps(row) + '\n')
                print({k: row[k] for k in ('target', 'model', 'h', 'seed', 'L', 'test_mae', 'time')}, flush=True)
# Après le pilote : additionner les temps (colonne 'time') pour estimer la durée du lancement complet,
# puis mettre PILOT = False et relancer la cellule (les fichiers déjà produits sont sautés).
# Utiliser "Save & Run All (Commit)" pour le lancement complet, afin que la sortie soit conservée.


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
             'GRU-exog7': 'GRU-brut', 'LSTM-exog7': 'LSTM-brut', 'GRU-exog5': 'GRU-brut', 'LSTM-exog5': 'LSTM-brut'}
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
