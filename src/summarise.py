"""Test summary: MAE, relative MAE versus the random walk, Diebold-Mariano tests, paired comparisons.
Writes test_summary.csv and test_dm_pairs.csv in $OIL_OUT.   python src/summarise.py"""
import hashlib
from run_test import *

PAIRS = [
    ('GRU-KPCA', 'GRU-brut'), ('GRU-UMAP', 'GRU-brut'),
    ('LSTM-KPCA', 'LSTM-brut'), ('LSTM-UMAP', 'LSTM-brut'),
    ('CEEMDAN-GRU', 'GRU-brut'), ('CEEMDAN-KPCA-GRU', 'GRU-KPCA'),
    ('CEEMDAN-UMAP-GRU', 'GRU-UMAP'), ('CEEMDAN-UMAP-GRU', 'CEEMDAN-KPCA-GRU'),
    ('GRU-KPCA-niveau', 'GRU-brut-niveau'), ('GRU-UMAP-niveau', 'GRU-brut-niveau'),
    ('LSTM-KPCA-niveau', 'LSTM-brut-niveau'), ('LSTM-UMAP-niveau', 'LSTM-brut-niveau'),
]

if __name__ == '__main__':
    files = {os.path.basename(p): p for p in glob.glob(f'{PRED_DIR}/*.npz')}
    print(len(files), 'forecast files found (expected 270)')
    rows, pairs, ERR = [], [], {}
    for target in TARGETS:
        for h in (1, 5, 10):
            yt = y0 = None
            seen = {}
            for name, _, _ in MODELS2:
                P = []
                for seed in VAL_SEEDS:
                    fn = pred_name(target, name, h, seed)
                    if fn in files:
                        z = np.load(files[fn], allow_pickle=True)
                        P.append(z['pt']); yt, y0 = z['yt'], z['y0t']
                if not P:
                    continue
                sig = hashlib.md5(np.concatenate(P).tobytes()).hexdigest()   # flags identical forecasts
                dup = seen.get(sig, '')
                seen.setdefault(sig, name)
                maes = [np.mean(np.abs(p - yt)) for p in P]
                e = np.abs(np.mean(P, axis=0) - yt)       # forecast = mean over seeds
                ERR[(target, h, name)] = e
                ep = np.abs(y0 - yt)                       # random walk
                stat, pv = dm_test(ep, e, h)
                rows.append(dict(target=target, h=h, model=name, n_seeds=len(P), mae_norm=np.mean(maes),
                                 mae_of_mean_forecast=e.mean(), mae_usd=e.mean() * sd[target],
                                 random_walk=ep.mean(), rel_mae_pct=100 * (e.mean() / ep.mean() - 1),
                                 DM_vs_rw=stat, p=pv, duplicate_of=dup))
            for a, b in PAIRS:
                if (target, h, a) in ERR and (target, h, b) in ERR:
                    stat, pv = dm_test(ERR[(target, h, b)], ERR[(target, h, a)], h)
                    pairs.append(dict(target=target, h=h, a=a, b=b, DM_a_better=stat, p=pv))
    pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT_DIR, 'test_summary.csv'), index=False)
    pd.DataFrame(pairs).round(4).to_csv(os.path.join(OUT_DIR, 'test_dm_pairs.csv'), index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
