import sys, numpy as np, pandas as pd
from scipy import stats

mode = sys.argv[1] if len(sys.argv) > 1 else "ctbert"
m = pd.read_csv("metriques_par_run.csv")
m = m[m.variante != "tfidf"]
if mode == "all":
    m = m[m.seed != 42]
else:
    m = m[~((m.protocole == "covid_ctbert") & (m.seed == 42))]
rng = np.random.default_rng(0)

def comp(d, a, b, prot, met):
    x = (d[a] - d[b]).dropna()
    bs = [rng.choice(x.values, len(x)).mean() for _ in range(10000)]
    try: pw = stats.wilcoxon(x).pvalue
    except ValueError: pw = np.nan
    return dict(protocole=prot, metrique=met, comparaison=f"{a} - {b}", n=len(x), diff=x.mean(),
                ic_bas=np.percentile(bs, 2.5), ic_haut=np.percentile(bs, 97.5),
                p_t=stats.ttest_1samp(x, 0).pvalue, p_wilcoxon=pw)

rows, extra = [], []
for prot in m.protocole.unique():
    for met in ["macro_f1", "mae", "qwk"]:
        d = m[m.protocole == prot].pivot(index="seed", columns="variante", values=met)
        if "ce" not in d: continue
        r = pd.DataFrame([comp(d, v, "ce", prot, met) for v in d.columns if v != "ce" and d[v].notna().sum() >= 3])
        if r.empty: continue
        r = r.sort_values("p_t").reset_index(drop=True)
        k = len(r)
        r["p_t_holm"] = np.minimum(1, np.maximum.accumulate((k - np.arange(k)) * r["p_t"].values))
        rows.append(r)
        if "full" in d and "no_consistency" in d:
            extra.append(comp(d, "full", "no_consistency", prot, met))
out = pd.concat(rows).round(4)
out.to_csv(f"tests_sans42_{mode}.csv", index=False)
pd.DataFrame(extra).round(4).to_csv(f"tests_full_vs_noconsistency_{mode}.csv", index=False)

print("=== mode:", mode, "===")
if mode != "all":
    print("\n-- COVID CT-BERT sans graine 42 (7 graines) --")
    print(out[out.protocole == "covid_ctbert"].to_string(index=False))
    print("\n-- moyennes CT-BERT --")
    print(m[m.protocole == "covid_ctbert"].groupby("variante")[["macro_f1", "mae", "qwk"]].mean().round(4).to_string())
print("\n-- résultats avec p Holm < 0,10 --")
print(out[out.p_t_holm < 0.10].to_string(index=False))
print("\n-- full contre no_consistency --")
print(pd.DataFrame(extra).round(4).to_string(index=False))
