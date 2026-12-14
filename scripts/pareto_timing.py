import sys, time, json
sys.path.insert(0, 'scripts')
from benchmark_models import MODELS, load_fing
import pandas as pd

trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
_, X = load_fing('data/datasetA_fing_recomputed.csv')
mask = trainA['log10_CO2'].notna()
Xc = X[mask.values]
yc = trainA.loc[mask, 'log10_CO2'].values.astype(float)

results = json.load(open('data/benchmark_results_fing_deduped.json'))
timing = {}
for name, builder in MODELS.items():
    t0 = time.time()
    m = builder()
    m.fit(Xc, yc)
    m.predict(Xc[:20])
    timing[name] = time.time() - t0
    print(name, round(timing[name], 3), 's', flush=True)

out = []
for name in MODELS:
    r2 = results['CO2'][name]['external_holdout']['R2']
    out.append((name, timing[name], r2))
out.sort(key=lambda x: x[1])
for name, t, r2 in out:
    print(f'{name:18s} fit_time={t:7.3f}s  CO2_holdout_R2={r2:7.3f}')

json.dump({n: {'fit_time_s': t, 'CO2_holdout_R2': r2} for n, t, r2 in out},
          open('data/model_timing_CO2.json', 'w'), indent=2)
print('wrote data/model_timing_CO2.json')
