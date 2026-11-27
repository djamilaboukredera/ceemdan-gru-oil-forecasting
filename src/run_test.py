"""Test-block forecasts for SWTI and FWTI (nine models, h = 1, 5, 10, three seeds).
One .npz per run in $OIL_OUT/test_preds; finished runs are skipped on restart.
The window and delta come from selection.SEL (chosen on validation only).

    python src/run_test.py
"""
from selection import *

PRED_DIR = os.path.join(OUT_DIR, 'test_preds')
os.makedirs(PRED_DIR, exist_ok=True)
TEST_RES = os.path.join(OUT_DIR, 'test_results.jsonl')

MODELS = [('CEEMDAN-KPCA-GRU', 'comp', 'KPCA'), ('CEEMDAN-UMAP-GRU', 'comp', 'UMAP'),
          ('CEEMDAN-GRU', 'comp', 'none'),
          ('GRU-brut', 'raw', 'GRU|none'), ('GRU-KPCA', 'raw', 'GRU|KPCA'), ('GRU-UMAP', 'raw', 'GRU|UMAP'),
          ('LSTM-brut', 'raw', 'LSTM|none'), ('LSTM-KPCA', 'raw', 'LSTM|KPCA'), ('LSTM-UMAP', 'raw', 'LSTM|UMAP')]
# the same raw networks, but trained on price levels instead of changes
MODELS_LEVEL = [(f"{k}-{'brut' if r == 'none' else r}-niveau", 'raw', f'{k}|{r}-niveau')
                for k in ('GRU', 'LSTM') for r in ('none', 'KPCA', 'UMAP')]
MODELS2 = MODELS + MODELS_LEVEL


def pred_name(target, model, h, seed):
    return f'{target}_{model}_h{h}_s{seed}.npz'


if __name__ == '__main__':
    for target in TARGETS:
        for h in (1, 5, 10):
            for name, fam, key in MODELS2:
                cfg = SEL[(fam, key, h)]
                red = None if cfg['reduc'] == 'none' else cfg['reduc']
                for seed in VAL_SEEDS:
                    fn = pred_name(target, name, h, seed)
                    if os.path.exists(f'{PRED_DIR}/{fn}'):
                        continue
                    try:
                        r = (predict_comp(target, red, cfg['L'], h, seed, delta=True) if fam == 'comp'
                             else predict_raw(target, cfg['kind'], red, cfg['L'], h, seed, cfg['delta']))
                    except Exception as e:
                        print('FAILED', target, name, h, seed, repr(e)[:200])
                        tf.keras.backend.clear_session()
                        continue
                    np.savez_compressed(f'{PRED_DIR}/{fn}', pv=r['pv'], pt=r['pt'], yv=r['yv'], yt=r['yt'],
                                        y0v=r['y0v'], y0t=r['y0t'], dates_t=r['dates_t'])
                    row = dict(target=target, model=name, h=h, seed=seed, L=cfg['L'], reduc=str(red),
                               delta=cfg['delta'], val_mae=r['val_mae'], test_mae=r['test_mae'],
                               persist_test=float(np.mean(np.abs(r['y0t'] - r['yt']))),
                               best_epochs=r['best_epochs'], time=r['time'])
                    with open(TEST_RES, 'a') as f:
                        f.write(json.dumps(row) + '\n')
                    print({k: row[k] for k in ('target', 'model', 'h', 'seed', 'L', 'val_mae', 'test_mae')}, flush=True)
