import glob, json, os
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score

TRUE_C = ["y_true", "true", "label", "gold", "target"]
PRED_C = ["y_pred", "pred", "prediction", "predicted"]
pick = lambda df, cands: next((c for c in cands if c in df.columns), None)

rows, preds, hist = [], [], []
for f in sorted(glob.glob("runs/**/predictions.csv", recursive=True)):
    d = os.path.dirname(f)
    parts = d.split(os.sep)
    df = pd.read_csv(f)
    tc, pc = pick(df, TRUE_C), pick(df, PRED_C)
    r = {"dossier": d, "protocole": parts[1] if len(parts) > 2 else "",
         "run": parts[-1], "n": len(df)}
    if tc and pc:
        r["macro_f1"] = f1_score(df[tc], df[pc], average="macro")
        r["accuracy"] = accuracy_score(df[tc], df[pc])
    else:
        print("Colonnes non reconnues dans", f, list(df.columns))
    for j in glob.glob(os.path.join(d, "*.json")):
        try:
            for k, v in json.load(open(j)).items():
                if isinstance(v, (int, float, str)):
                    r.setdefault(k, v)
        except Exception:
            pass
    rows.append(r)
    name = "/".join(parts[1:])
    df.insert(0, "run", name)
    preds.append(df)
    for h in glob.glob(os.path.join(d, "history*.csv")):
        x = pd.read_csv(h)
        x.insert(0, "run", name)
        hist.append(x)

res = pd.DataFrame(rows)
res.to_csv("resultats_resume.csv", index=False)
with pd.ExcelWriter("resultats_complets.xlsx") as w:
    res.to_excel(w, sheet_name="resume", index=False)
    if hist:
        pd.concat(hist).to_excel(w, sheet_name="historique", index=False)
    for f in ["comparaison_protocoles.csv", "summary.csv"]:
        if os.path.exists(f):
            pd.read_csv(f).to_excel(w, sheet_name=f.replace(".csv", "")[:30], index=False)
pd.concat(preds).to_csv("toutes_predictions.csv.gz", index=False)
print(len(res), "runs consolidés")
