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

# CELLULE R2 : lanceur (reprise automatique). Commencer par PILOT = True.
PILOT = False         # False : lancement complet (le pilote déjà produit est sauté) ; True : SWTI, h=1, graine 42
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
             ('LSTM-exog5',            'raw',  'LSTM|none', 'RAW5'),
             ('LSTM-exog7-delta',      'raw',  'LSTM|none', 'RAW7'),   # variante : prévision de la variation
             ('LSTM-exog5-delta',      'raw',  'LSTM|none', 'RAW5'),
             ('GRU-exog7-delta',       'raw',  'GRU|none',  'RAW7'),   # variante : prévision de la variation à tous les horizons
             ('GRU-exog5-delta',       'raw',  'GRU|none',  'RAW5')]

# --- reprise : copier les prévisions déjà calculées (jeu de données attaché en entrée) pour qu'elles soient sautées
EXPECTED = {f'{t}_{m[0]}_h{h}_s{sd_}.npz' for t in ('SWTI', 'FWTI') for h in (1, 5, 10) for m in MODELS_R4 for sd_ in VAL_SEEDS}
n_rep = 0
for p in glob.glob(f'{RESULTS}/*.npz', recursive=True):
    fn = os.path.basename(p)
    if fn in EXPECTED and not os.path.exists(f'{R4_DIR}/{fn}'):
        shutil.copy(p, f'{R4_DIR}/{fn}'); n_rep += 1
for p in glob.glob(f'{RESULTS}/test_results_r4.jsonl', recursive=True):
    if not os.path.exists(R4_RES):
        shutil.copy(p, R4_RES)
print(n_rep, 'fichiers repris (attendu 216) | présents dans', R4_DIR, ':', len(glob.glob(f'{R4_DIR}/*.npz')))

TG_R, H_R, SEEDS_R = (['SWTI'], (1,), (42,)) if PILOT else (['SWTI', 'FWTI'], (1, 5, 10), VAL_SEEDS)
for target in TG_R:
    for h in H_R:
        for name, fam, key, exk in MODELS_R4:
            cfg = SEL[(fam, key, h)]
            if name.endswith('-delta'):
                cfg = dict(cfg, delta=True)       # comme le GRU brut : la variation, non le niveau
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


