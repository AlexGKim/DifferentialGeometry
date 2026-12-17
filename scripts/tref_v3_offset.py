"""Per-band peaks (tref_rule.peaks_v3) on the analysis sample, and the median r - g peak offset over objects where
both bands have a quad vertex: the R_MINUS_G of t_ref rule v3.  Writes runs/conv-out/tref_v3_peaks.csv."""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dgsn.data.sample import analysis_sample
from tref_rule import peaks_v3
A = analysis_sample(); rows = []
for n in A.index:
    z = float(A.loc[n].redshift); P = peaks_v3(n, z); r = dict(name=n, z=z, t0=float(A.loc[n].t0))
    for k in ('g', 'r'):
        p = P[k] or {}
        r.update({f'{k}_t': p.get('t', np.nan), f'{k}_kind': p.get('kind', '-'), f'{k}_snr': p.get('snr', np.nan), f'{k}_cov': p.get('cov', False)})
    rows.append(r)
D = pd.DataFrame(rows).set_index('name'); D.to_csv(sys.argv[1] if len(sys.argv) > 1 else '/Users/akim/Projects/DifferentialGeometry/runs/conv-out/tref_v3_peaks.csv')
q = D[(D.g_kind == 'quad') & (D.r_kind == 'quad')]; d = q.r_t - q.g_t; dr = d / (1 + q.z)
print(f'both quad: N {len(q)}; r - g obs d: median {d.median():+.4f} mean {d.mean():+.3f} sd {d.std():.3f} IQR {d.quantile(.25):+.2f}..{d.quantile(.75):+.2f}; rest d median {dr.median():+.4f}')
print(f'g covered {int(D.g_cov.sum())}, r covered {int(D.r_cov.sum())}, neither {int((~D.g_cov & ~D.r_cov).sum())}, r covered and g not {int((~D.g_cov & D.r_cov).sum())}')
