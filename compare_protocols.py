"""Compare le protocole renforce (runs/covid_roberta) a l'ancien (runs/ancien_protocole).
Usage: python compare_protocols.py [--new runs/covid_roberta] [--old runs/ancien_protocole]
Sorties: tableaux a l'ecran + compare_protocols.csv / compare_protocols.png / compare_protocols.pdf
"""
import argparse, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.metrics import f1_score, accuracy_score
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('--new', default='runs/covid_roberta'); ap.add_argument('--old', default='runs/ancien_protocole')
ap.add_argument('--base', default='ce'); ap.add_argument('--variant', default='factorized')
ap.add_argument('--seeds', nargs='+', type=int, default=[13, 42, 87, 101, 202, 303, 404, 505])
ap.add_argument('--boot', type=int, default=20000); ap.add_argument('--out', default='compare_protocols')
a = ap.parse_args()

def load(root, v, s):
    f = Path(root) / f'{v}_{s}' / 'predictions.csv'
    if not f.exists(): return None
    d = pd.read_csv(f); y, p = d.y_true.to_numpy(), d.y_pred.to_numpy()
    return dict(macro_f1=100 * f1_score(y, p, labels=range(5), average='macro', zero_division=0), accuracy=100 * accuracy_score(y, p))

R = {}
for proto, root in [('ancien', a.old), ('renforce', a.new)]:
    for v in [a.base, a.variant]:
        for s in a.seeds:
            m = load(root, v, s)
            if m: R[(proto, v, s)] = m
seeds = [s for s in a.seeds if all((p, v, s) in R for p in ['ancien', 'renforce'] for v in [a.base, a.variant])]
print(f'Graines completes dans les deux protocoles : {seeds} (n={len(seeds)})')
if len(seeds) < 2: raise SystemExit('Pas assez de graines communes terminees.')

def col(p, v, k='macro_f1'): return np.array([R[(p, v, s)][k] for s in seeds])

rows = []
for p in ['ancien', 'renforce']:
    for v in [a.base, a.variant]:
        for k in ['macro_f1', 'accuracy']:
            x = col(p, v, k); rows.append(dict(protocole=p, variante=v, metrique=k, moyenne=x.mean(), ecart_type=x.std(ddof=1)))
T = pd.DataFrame(rows); print('\n=== Moyenne +- ecart-type (points %) ==='); print(T.round(2).to_string(index=False))

def test(x, label):
    d = dict(comparaison=label, n=len(x), moyenne=x.mean(), ecart_type=x.std(ddof=1), graines_positives=int((x > 0).sum()))
    d['p_t'] = stats.ttest_1samp(x, 0).pvalue
    d['p_wilcoxon'] = stats.wilcoxon(x).pvalue if len(x) >= 5 and np.any(x != 0) else np.nan
    rng = np.random.default_rng(2026); bs = rng.choice(x, (a.boot, len(x))).mean(1)
    d['ic95_bas'], d['ic95_haut'] = np.quantile(bs, [.025, .975]); return d

dA = col('ancien', a.variant) - col('ancien', a.base); dN = col('renforce', a.variant) - col('renforce', a.base)
S = [test(dA, f'{a.variant} - {a.base} (ancien)'), test(dN, f'{a.variant} - {a.base} (renforce)'), test(dA - dN, 'difference des differences (ancien - renforce)')]
S = pd.DataFrame(S); print('\n=== Effet de la supervision structuree par protocole (macro-F1, points) ==='); print(S.round(3).to_string(index=False))

ceA, ceN = col('ancien', a.base), col('renforce', a.base)
w = stats.ttest_ind(ceN, ceA, equal_var=False); mw = stats.mannwhitneyu(ceN, ceA)
print(f'\n=== Effet du protocole sur {a.base} (macro-F1) ===')
print(f'ancien {ceA.mean():.2f} +- {ceA.std(ddof=1):.2f} | renforce {ceN.mean():.2f} +- {ceN.std(ddof=1):.2f} | diff {ceN.mean()-ceA.mean():+.2f} points')
print(f'Welch p={w.pvalue:.4g} ; Mann-Whitney p={mw.pvalue:.4g} (les entrainements sont independants, graines identiques seulement nominalement)')

pd.concat([T.assign(table='moyennes'), S.assign(table='effets')]).to_csv(a.out + '.csv', index=False)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for i, p in enumerate(['ancien', 'renforce']):
    ax[0].plot([i * 3, i * 3 + 1], [col(p, a.base), col(p, a.variant)], '-o', color='gray', alpha=.5)
    ax[0].plot([i * 3, i * 3 + 1], [col(p, a.base).mean(), col(p, a.variant).mean()], '-s', color='C%d' % i, lw=3)
ax[0].set_xticks([0, 1, 3, 4]); ax[0].set_xticklabels([f'{a.base}\nancien', f'{a.variant}\nancien', f'{a.base}\nrenforce', f'{a.variant}\nrenforce'])
ax[0].set_ylabel('Macro-F1 test (%)'); ax[0].set_title('Par graine (gris) et moyenne')
ax[1].boxplot([dA, dN], labels=['ancien', 'renforce']); ax[1].axhline(0, color='k', lw=.8)
ax[1].set_ylabel(f'{a.variant} - {a.base} (points)'); ax[1].set_title('Gain par graine')
fig.tight_layout(); fig.savefig(a.out + '.png', dpi=300); fig.savefig(a.out + '.pdf')

