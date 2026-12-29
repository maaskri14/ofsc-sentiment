import pandas as pd
m = pd.read_csv("metriques_par_run.csv")
m = m[m.variante != "tfidf"].copy()
g = m.groupby(["protocole", "variante"])
m["med_f1"] = g["macro_f1"].transform("median")
m["mad_f1"] = g["macro_f1"].transform(lambda s: (s - s.median()).abs().median())
m["ecart_f1"] = m["macro_f1"] - m["med_f1"]
m["z_robuste"] = m["ecart_f1"] / (1.4826 * m["mad_f1"].clip(lower=0.002))
m["med_ce"] = m.groupby("protocole")["macro_f1"].transform(lambda s: s[m.loc[s.index, "variante"] == "ce"].median())
a = m[(m.z_robuste.abs() > 3) | (m.ecart_f1 < -0.02)]
cols = ["protocole", "variante", "seed", "macro_f1", "med_f1", "ecart_f1", "z_robuste", "mae", "qwk", "off_by_2plus"]
a = a.sort_values("ecart_f1")[cols].round(4)
a.to_csv("anomalies.csv", index=False)
print(a.to_string(index=False))
print("\nruns les plus bas par protocole:")
print(m.sort_values("macro_f1").groupby("protocole").head(3)[cols[:5]+["mae","qwk"]].round(4).to_string(index=False))
