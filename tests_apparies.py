import numpy as np, pandas as pd
from scipy import stats

m = pd.read_csv("metriques_par_run.csv")
m = m[m.variante != "tfidf"]
rng = np.random.default_rng(0)
rows = []
for (prot, met), _ in [((p, k), 0) for p in m.protocole.unique() for k in ["macro_f1", "mae", "qwk"]]:
    d = m[m.protocole == prot].pivot(index="seed", columns="variante", values=met)
    if "ce" not in d: continue
    res = []
    for v in [c for c in d.columns if c != "ce"]:
        x = (d[v] - d["ce"]).dropna()
        if len(x) < 3: continue
        bs = [rng.choice(x.values, len(x)).mean() for _ in range(10000)]
        p_t = stats.ttest_1samp(x, 0).pvalue
        try: p_w = stats.wilcoxon(x).pvalue
        except ValueError: p_w = np.nan
        res.append(dict(protocole=prot, metrique=met, variante=v, n=len(x), diff=x.mean(),
                        ic_bas=np.percentile(bs, 2.5), ic_haut=np.percentile(bs, 97.5), p_t=p_t, p_wilcoxon=p_w))
    if res:
        r = pd.DataFrame(res).sort_values("p_t")
        k = len(r)
        r["p_t_holm"] = np.minimum(1, np.maximum.accumulate((k - np.arange(k)) * r["p_t"].values))
        rows.append(r)
out = pd.concat(rows)
out.round(4).to_csv("tests_apparies.csv", index=False)
print(out.round(4).to_string(index=False))
