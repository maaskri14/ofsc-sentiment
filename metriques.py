import re
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, accuracy_score

df = pd.read_csv("toutes_predictions.csv.gz")
rows = []
for run, g in df.groupby("run", sort=True):
    yt, yp = g["y_true"].to_numpy(), g["y_pred"].to_numpy()
    P = g[[c for c in g.columns if c.startswith("p_")]].to_numpy()
    K = P.shape[1]
    exp = (P * np.arange(K)).sum(1)
    protocole, _, nom = run.partition("/")
    mt = re.match(r"^(.*?)_(\d+)$", nom)
    variante, seed = (mt.group(1), int(mt.group(2))) if mt else (nom, -1)
    rows.append(dict(
        protocole=protocole, variante=variante, seed=seed, run=run, n=len(g),
        macro_f1=f1_score(yt, yp, average="macro"),
        accuracy=accuracy_score(yt, yp),
        mae=np.abs(yt - yp).mean(),
        qwk=cohen_kappa_score(yt, yp, weights="quadratic", labels=list(range(K))),
        mae_attendu=np.abs(yt - exp).mean(),
        off_by_2plus=(np.abs(yt - yp) >= 2).mean(),
    ))
m = pd.DataFrame(rows)
m.to_csv("metriques_par_run.csv", index=False)

res = pd.read_csv("resultats_resume.csv")
res["run"] = res["protocole"] + "/" + res["run"]
chk = m.merge(res[["run", "macro_f1"]], on="run", suffixes=("", "_csv"))
print("runs:", len(m), "| appariés:", len(chk), "| écart max macro_f1:", (chk.macro_f1 - chk.macro_f1_csv).abs().max())

g2 = m.groupby(["protocole", "variante"])
agg = g2[["macro_f1", "mae", "qwk", "off_by_2plus"]].agg(["mean", "std"]).round(4)
agg["n_seeds"] = g2.size()
agg.to_csv("metriques_resume.csv")
print(agg.to_string())
