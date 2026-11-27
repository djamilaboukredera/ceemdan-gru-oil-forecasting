"""Leakage ladder at h=1: S0 (non-causal decomposition, test-monitored early stopping) to S3 (causal, validation-monitored).
Needs the non-causal channels CH_NC_M500_L80_K6.npz (OIL_NC) and the S3 forecasts from run_test.py."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from selection import *

 
CH_CAUSAL = CH
p = os.environ.get('OIL_NC', os.path.join(OUT_DIR, 'CH_NC_M500_L80_K6.npz'))
CH_NC = {k: v for k, v in np.load(p).items()}
print('canaux causaux     :', {k: v.shape for k, v in CH_CAUSAL.items()})
print('canaux non causaux :', {k: v.shape for k, v in CH_NC.items()})
print('clés SEL (comp)    :', [k for k in SEL if k[0] == 'comp'][:6])

 
for name, C in (('causal', CH_CAUSAL), ('non causal', CH_NC)):
    for tgt in TARGETS:
        dk = C[tgt][1:, :, -1] - C[tgt][:-1, :, -1]      # variation de chaque canal, h = 1
        dp = dk.sum(1)                                   # variation du prix
        print(f'{name:<11} {tgt} | rapport = {dk.std(0).sum() / dp.std():.2f}')
 

 
def predict_comp_v2(target, reduc, L, h, seed, delta=True, epochs=80, monitor='val'):
    smp = build_samples_comp(target, reduc, L, h)
    tr, va, te = smp['train'], smp['val'], smp['test']
    def feats(d, k):
        c = d['chan'][:, k, :, None]
        return c if d['exog'] is None else np.concatenate([c, d['exog']], axis=2)
    pv = np.zeros(len(va['y']), dtype=np.float64)
    pt = np.zeros(len(te['y']), dtype=np.float64)
    best_eps, t0 = [], time.time()
    mon = va if monitor == 'val' else te
    for k in range(K_FIX):
        set_seed(seed + 1000 * k)
        o_tr = tr['E0'][:, k] if delta else 0.0
        o_va = va['E0'][:, k] if delta else 0.0
        o_te = te['E0'][:, k] if delta else 0.0
        o_mon = o_va if monitor == 'val' else o_te
        Xtr, Xva, Xte = feats(tr, k), feats(va, k), feats(te, k)
        Xmon = Xva if monitor == 'val' else Xte
        model = build_gru(L, Xtr.shape[2])
        hist = model.fit(Xtr, tr['E1'][:, k] - o_tr,
                         validation_data=(Xmon, mon['E1'][:, k] - o_mon),
                         epochs=epochs, batch_size=32, callbacks=_cbs(), verbose=0)
        pv += model.predict(Xva, verbose=0).flatten() + o_va
        pt += model.predict(Xte, verbose=0).flatten() + o_te
        best_eps.append(int(np.argmin(hist.history['val_loss'])) + 1)
        tf.keras.backend.clear_session()
    return _pack(va, te, pv, pt, best_eps, time.time() - t0)
 
 
def predict_raw_v2(target, kind, reduc, L, h, seed, delta, epochs=80, monitor='val'):
    smp = build_samples(target, reduc, L, h)
    tr, va, te = smp['train'], smp['val'], smp['test']
    off = lambda d: d['y_origin'] if delta else 0.0
    Xtr, Xva, Xte = (_raw_inputs(d, reduc) for d in (tr, va, te))
    mon, Xmon = (va, Xva) if monitor == 'val' else (te, Xte)
    t0 = time.time()
    set_seed(seed)
    model = build_rnn(kind, L, Xtr.shape[2])
    hist = model.fit(Xtr, tr['y'] - off(tr), validation_data=(Xmon, mon['y'] - off(mon)),
                     epochs=epochs, batch_size=32, callbacks=_cbs(), verbose=0)
    pv = model.predict(Xva, verbose=0).flatten() + off(va)
    pt = model.predict(Xte, verbose=0).flatten() + off(te)
    tf.keras.backend.clear_session()
    return _pack(va, te, pv, pt, [int(np.argmin(hist.history['val_loss'])) + 1], time.time() - t0)
 
print('fonctions v2 définies')
 


# %% CELLULE N5 : lanceur (avec reprise automatique)
 
LAD_DIR = os.path.join(OUT_DIR, 'ladder_preds')
LAD_RES = os.path.join(OUT_DIR, 'ladder_results.jsonl')
os.makedirs(LAD_DIR, exist_ok=True)
STAGES = {'S0': ('nc', 'test'), 'S1': ('nc', 'val'), 'S2': ('causal', 'test')}
LAD_MODELS = [('CEEMDAN-KPCA-GRU', 'KPCA'), ('CEEMDAN-UMAP-GRU', 'UMAP'), ('CEEMDAN-GRU', 'none')]
 
def _save(stage, target, name, h, seed, cfg, r):
    fn = f'{LAD_DIR}/{stage}_{target}_{name}_h{h}_s{seed}.npz'
    np.savez_compressed(fn, pv=r['pv'], pt=r['pt'], yv=r['yv'], yt=r['yt'],
                        y0v=r['y0v'], y0t=r['y0t'], dates_t=r['dates_t'])
    with open(LAD_RES, 'a') as f:
        f.write(json.dumps(dict(stage=stage, target=target, model=name, h=h, seed=seed, L=cfg['L'],
                                val_mae=r['val_mae'], test_mae=r['test_mae'],
                                persist_test=float(np.mean(np.abs(r['y0t'] - r['yt']))))) + '\n')
    print(stage, target, name, h, seed, 'test_mae =', round(r['test_mae'], 4), flush=True)
 
def run_stage(stage, targets=TARGETS, h=1, seeds=VAL_SEEDS):
    global CH
    chan, monitor = STAGES[stage]
    CH_SAVE = CH
    CH = CH_NC if chan == 'nc' else CH_CAUSAL
    try:
        for target in targets:
            for name, key in LAD_MODELS:
                cfg = SEL[('comp', key, h)]
                red = None if cfg['reduc'] == 'none' else cfg['reduc']
                for seed in seeds:
                    fn = f'{LAD_DIR}/{stage}_{target}_{name}_h{h}_s{seed}.npz'
                    if os.path.exists(fn):
                        continue
                    r = predict_comp_v2(target, red, cfg['L'], h, seed, cfg['delta'], monitor=monitor)
                    _save(stage, target, name, h, seed, cfg, r)
    finally:
        CH = CH_SAVE
 
def run_raw_testmon(targets=TARGETS, h=1, seeds=VAL_SEEDS):
    # Le modèle brut n'utilise pas la décomposition : une seule version (arrêt sur le test)
    cfg = SEL[('raw', 'GRU|none', h)]
    for target in targets:
        for seed in seeds:
            fn = f'{LAD_DIR}/RAW_TESTMON_{target}_GRU-brut_h{h}_s{seed}.npz'
            if os.path.exists(fn):
                continue
            r = predict_raw_v2(target, 'GRU', None, cfg['L'], h, seed, cfg['delta'], monitor='test')
            _save('RAW_TESTMON', target, 'GRU-brut', h, seed, cfg, r)
 
print('lanceur défini')

#               Utilisez "Save & Run All (Commit)" ; environ 3,5 h au total (estimation)
 
RUN_LADDER = True      # about 3.5 h on one T4 GPU
if RUN_LADDER:
    for st in ('S1', 'S0', 'S2'):
        run_stage(st)
    run_raw_testmon()
 


# %% CELLULE N7 : échelle des fuites (analyse, sans GPU)
 
def load_runs(stage, target, name, h=1):
    out = []
    for seed in VAL_SEEDS:
        if stage == 'S3' or (name == 'GRU-brut' and stage == 'S1'):
            pat = f'{OUT_DIR}/test_preds/{target}_{name}_h{h}_s{seed}.npz'
            fn = glob.glob(pat, recursive=True)
        elif name == 'GRU-brut':                       # S0 et S2 : arrêt sur le test
            fn = glob.glob(f'{LAD_DIR}/RAW_TESTMON_{target}_{name}_h{h}_s{seed}.npz')
        else:
            fn = glob.glob(f'{LAD_DIR}/{stage}_{target}_{name}_h{h}_s{seed}.npz')
        if not fn:
            return None
        out.append(np.load(fn[0], allow_pickle=True))
    return out
 
rows = []
for target in TARGETS:
    for name in ['CEEMDAN-KPCA-GRU', 'CEEMDAN-UMAP-GRU', 'CEEMDAN-GRU', 'GRU-brut']:
        for stage in ('S0', 'S1', 'S2', 'S3'):
            Z = load_runs(stage, target, name)
            if Z is None:
                continue
            yt, y0 = Z[0]['yt'], Z[0]['y0t']
            e = np.abs(np.mean([z['pt'] for z in Z], axis=0) - yt)
            ep = np.abs(y0 - yt)
            stat, pv = dm_test(ep, e, 1)               # > 0 : le modèle est meilleur que la persistance
            rows.append(dict(cible=target, modele=name, etape=stage,
                             mae_moyen_seeds=np.mean([np.mean(np.abs(z['pt'] - yt)) for z in Z]),
                             persistance=ep.mean(), ecart_pct=100 * (e.mean() / ep.mean() - 1),
                             DM=stat, p=pv))
if rows:
    R = pd.DataFrame(rows).round(4)
    print(R.to_string(index=False))
    R.to_csv(os.path.join(OUT_DIR, 'ladder_summary.csv'), index=False)
 

