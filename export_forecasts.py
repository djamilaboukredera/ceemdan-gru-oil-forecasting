"""Collect the test-block forecasts of all runs into one csv (normalised units).

Reads $OIL_OUT/test_preds/*.npz (written by run_test.py) and writes forecasts/forecasts_test.csv with
one row per run and target date: target, model, horizon h, seed, forecast date, forecast origin value,
realised value and forecast. Values are standardised with the training-block mean and standard deviation.

    python src/export_forecasts.py
"""
import os, glob, re
import numpy as np, pandas as pd

OUT_DIR = os.environ.get('OIL_OUT', 'results')
rows = []
for p in sorted(glob.glob(os.path.join(OUT_DIR, 'test_preds', '*.npz'))):
    m = re.match(r'(SWTI|FWTI)_(.+)_h(\d+)_s(\d+)\.npz', os.path.basename(p))
    target, model, h, seed = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
    z = np.load(p, allow_pickle=True)
    rows.append(pd.DataFrame({'target': target, 'model': model, 'h': h, 'seed': seed,
                              'date': z['dates_t'], 'origin_value': z['y0t'],
                              'actual': z['yt'], 'forecast': z['pt']}))
df = pd.concat(rows, ignore_index=True)
os.makedirs('forecasts', exist_ok=True)
df.round(6).to_csv('forecasts/forecasts_test.csv', index=False)
print(len(df), 'rows from', len(rows), 'runs')
