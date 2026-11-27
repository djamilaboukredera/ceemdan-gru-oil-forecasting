"""Validation grid on SWTI (window L in {40,60,80}, with/without delta, three seeds).
Results are appended to $OIL_OUT/val_W.jsonl; finished runs are skipped on restart.

    python src/run_validation.py
"""
from pipeline import *

VAL_FILE = os.path.join(OUT_DIR, 'val_W.jsonl')


def load_done():
    done = set()
    if os.path.exists(VAL_FILE):
        for line in open(VAL_FILE):
            r = json.loads(line)
            done.add((r['family'], r['kind'], r['reduc'], r['L'], r['h'], r['delta'], r['seed']))
    return done


TG = 'SWTI'
grid = [('comp', 'CEEMDAN', reduc, L, h, True, seed)
        for L in (40, 60, 80) for h in (1, 5, 10) for reduc in ('KPCA', 'UMAP', None) for seed in VAL_SEEDS]
grid += [('raw', kind, reduc, L, h, delta, seed)
         for L in (40, 60, 80) for h in (1, 5, 10) for kind in ('GRU', 'LSTM')
         for reduc in (None, 'KPCA', 'UMAP') for delta in (False, True) for seed in VAL_SEEDS]

if __name__ == '__main__':
    done = load_done()
    for fam, kind, reduc, L, h, delta, seed in grid:
        if (fam, kind, reduc, L, h, delta, seed) in done:
            continue
        try:
            r = (fit_validate_comp(TG, reduc, L, h, seed, delta=delta) if fam == 'comp'
                 else fit_validate_raw(TG, kind, reduc, L, h, seed, delta))
        except Exception as e:
            print('FAILED', fam, kind, reduc, L, h, delta, seed, repr(e)[:200])
            tf.keras.backend.clear_session()
            continue
        r.update(target=TG, family=fam, kind=kind, reduc=reduc, L=L, h=h, delta=delta, seed=seed)
        with open(VAL_FILE, 'a') as f:
            f.write(json.dumps(r) + '\n')
        print({k: r[k] for k in ('family', 'kind', 'reduc', 'L', 'h', 'delta', 'seed', 'val_mae')}, flush=True)
