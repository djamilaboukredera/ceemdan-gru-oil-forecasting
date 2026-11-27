"""Selection of window length and delta on the SWTI validation block (mean MAE over three seeds).
The selected configuration is used unchanged for FWTI. Import SEL from here."""
from pipeline import *


def read_jsonl(patterns):
    rows = []
    for pat in patterns:
        for p in glob.glob(pat, recursive=True):
            rows += [json.loads(l) for l in open(p) if l.strip()]
    return rows


recs = []
for r in read_jsonl([os.path.join(OUT_DIR, 'val_W.jsonl')]):
    recs.append(dict(family=r['family'], kind=r['kind'], reduc=r['reduc'], L=r['L'], h=r['h'],
                     delta=r['delta'], seed=r['seed'], val_mae=r['val_mae']))
V = pd.DataFrame(recs)
V['reduc'] = V['reduc'].fillna('none')
V = V.drop_duplicates(subset=['family', 'kind', 'reduc', 'L', 'h', 'delta', 'seed'])
G = (V.groupby(['family', 'kind', 'reduc', 'L', 'h', 'delta'])
       .agg(mae=('val_mae', 'mean'), n=('seed', 'nunique')).reset_index())
G = G[G['n'] == 3]

SEL = {}
for h in (1, 5, 10):
    for reduc in ('KPCA', 'UMAP', 'none'):
        c = G[(G.family == 'comp') & (G.reduc == reduc) & (G.h == h) & (G.delta == True)]
        if len(c):
            row = c.loc[c['mae'].idxmin()]
            SEL[('comp', reduc, h)] = dict(L=int(row['L']), reduc=reduc, delta=True, val_mae=float(row['mae']))
    for kind in ('GRU', 'LSTM'):
        for reduc in ('none', 'KPCA', 'UMAP'):
            c = G[(G.family == 'raw') & (G.kind == kind) & (G.reduc == reduc) & (G.h == h)]
            if len(c):
                row = c.loc[c['mae'].idxmin()]
                SEL[('raw', f'{kind}|{reduc}', h)] = dict(L=int(row['L']), reduc=reduc, delta=bool(row['delta']),
                                                         val_mae=float(row['mae']), kind=kind)

if __name__ == '__main__':
    for k, v in sorted(SEL.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
        print(k, v)
