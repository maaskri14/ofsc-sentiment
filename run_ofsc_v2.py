import argparse, json, random, re, hashlib, platform, itertools
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, cohen_kappa_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from scipy import stats
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

K = 5
DEFAULT_LABELS = ['Extremely Negative', 'Negative', 'Neutral', 'Positive', 'Extremely Positive']
# variant: (ordinal, auxiliary, consistency, special)
VARIANTS = {'ce': (0, 0, 0, None), 'ordinal': (1, 0, 0, None), 'factorized': (0, 1, 0, None),
            'no_consistency': (1, 1, 0, None), 'full': (1, 1, 1, None),
            'emd': (0, 0, 0, 'emd'),          # squared-EMD ordinal baseline (CE + EMD)
            'coral': (0, 0, 0, 'coral'),      # CORAL rank-consistent baseline (Cao et al. 2020)
            'cons_only': (0, 1, 1, None)}     # CE + auxiliary + consistency (no ordinal): isolates consistency


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def normalize(s):
    s = re.sub(r'https?://\S+', 'HTTPURL', str(s)); s = re.sub(r'@\w+', '@USER', s)
    return re.sub(r'\s+', ' ', s).strip()


def read_csv(path, a):
    try: d = pd.read_csv(path, encoding='utf-8')
    except UnicodeDecodeError: d = pd.read_csv(path, encoding='latin-1')
    need = {a.text_col, a.label_col}
    if not need.issubset(d.columns): raise ValueError(f'Missing columns: {need - set(d.columns)}')
    d = d.dropna(subset=list(need)).copy()
    labels = a.labels
    unknown = set(d[a.label_col]) - set(labels)
    if unknown: raise ValueError(f'Unknown labels: {unknown}')
    d['row_id'] = d.index
    d['text'] = d[a.text_col].map(normalize)
    d = d[d.text.str.len() > 0].copy()
    d['Sentiment'] = d[a.label_col]
    d['y'] = d[a.label_col].map({v: i for i, v in enumerate(labels)})
    d['key'] = d.text.str.casefold()
    return d


def prepare(a, root):
    tr = read_csv(a.train, a)
    if a.test: te = read_csv(a.test, a)
    else:  # single-file corpora: fixed stratified held-out test split
        tr, te = train_test_split(tr, test_size=a.test_size, stratify=tr.y, random_state=a.split_seed)
    rep = {'train_read': len(tr), 'test_read': len(te)}
    ov = tr.key.isin(set(te.key)); rep['train_rows_overlapping_test_removed'] = int(ov.sum()); tr = tr[~ov].copy()
    rep['train_after_overlap'] = len(tr)
    c = tr.groupby('key').y.nunique(); bad = set(c[c > 1].index)
    rep['training_conflicting_keys_removed'] = len(bad)
    tr = tr[~tr.key.isin(bad)]; rep['train_after_conflict_removal'] = len(tr)
    n0 = len(tr); tr = tr.drop_duplicates('key').copy(); rep['train_duplicates_removed'] = n0 - len(tr)
    rep['test_duplicate_rows_retained'] = int(te.key.duplicated().sum())
    fit, val = train_test_split(tr, test_size=a.val_size, stratify=tr.y, random_state=a.split_seed)
    rep.update(train_final=len(fit), validation_final=len(val), test_final=len(te))
    rep['class_counts'] = {n: d.Sentiment.value_counts().to_dict() for n, d in [('train', fit), ('validation', val), ('test', te)]}
    paths = [a.train] + ([a.test] if a.test else [])
    rep['sha256'] = {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
    (root / 'data_audit.json').write_text(json.dumps(rep, indent=2))
    pd.concat([fit.assign(split='train'), val.assign(split='validation'), te.assign(split='test')])[['row_id', 'split', 'y']].to_csv(root / 'split_manifest.csv', index=False)
    return fit, val, te


class Tweets(Dataset):
    def __init__(self, d, tok, L):
        self.enc = tok(d.text.tolist(), truncation=True, max_length=L, padding=False); self.y = d.y.to_numpy()
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return {k: v[i] for k, v in self.enc.items()}, int(self.y[i])


def loader(d, tok, a, shuffle=False, seed=0):
    def collate(items):
        x, y = zip(*items); return tok.pad(list(x), padding=True, return_tensors='pt'), torch.tensor(y)
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(Tweets(d, tok, a.max_length), batch_size=a.batch_size, shuffle=shuffle, collate_fn=collate, num_workers=0, generator=g)


class Model(nn.Module):
    def __init__(self, name, variant):
        super().__init__(); self.encoder = AutoModel.from_pretrained(name); h = self.encoder.config.hidden_size
        self.special = VARIANTS[variant][3]
        self.drop = nn.Dropout(.1); self.global_head = nn.Linear(h, K); self.polarity = nn.Linear(h, 3); self.intensity = nn.Linear(h, 2)
        self.coral_fc = nn.Linear(h, 1, bias=False); self.coral_b = nn.Parameter(torch.linspace(1.5, -1.5, K - 1))
    def forward(self, x):
        z = self.encoder(**x).last_hidden_state; m = x['attention_mask'].unsqueeze(-1)
        h = self.drop((z * m).sum(1) / m.sum(1).clamp_min(1))
        g = self.global_head(h)
        if self.special == 'coral': g = self.coral_fc(h) + self.coral_b  # (B,4) cumulative logits
        return g, self.polarity(h), self.intensity(h)


def class_probs(g, special):
    if special != 'coral': return g.softmax(-1)
    s = torch.sigmoid(g); one = torch.ones_like(s[:, :1]); zero = torch.zeros_like(s[:, :1])
    p = (torch.cat([one, s], 1) - torch.cat([s, zero], 1)).clamp_min(1e-8)
    return p / p.sum(1, keepdim=True)


def objective(out, y, variant, a):
    g, p, i = out; o, aux, c, sp = VARIANTS[variant]
    tgt = nn.functional.one_hot(y, K).float(); tc = tgt.cumsum(-1)[:, :-1]
    if sp == 'coral':
        levels = (y.unsqueeze(1) > torch.arange(K - 1, device=y.device)).float()
        return nn.functional.binary_cross_entropy_with_logits(g, levels)
    prob = g.softmax(-1); loss = nn.functional.cross_entropy(g, y)
    if sp == 'emd': loss = loss + a.ordinal_weight * (prob.cumsum(-1) - tgt.cumsum(-1)).square().sum(1).mean()
    if o: loss = loss + a.ordinal_weight * (prob.cumsum(-1)[:, :-1] - tc).square().mean()
    if aux:
        pol = torch.where(y < 2, 0, torch.where(y == 2, 1, 2)); ext = ((y == 0) | (y == K - 1)).long(); nn_ = y != 2
        li = nn.functional.cross_entropy(i[nn_], ext[nn_]) if nn_.any() else i.sum() * 0
        loss = loss + a.aux_weight * (nn.functional.cross_entropy(p, pol) + li)
    if c:
        pp, ii = p.softmax(-1), i.softmax(-1)
        q = torch.stack([pp[:, 0] * ii[:, 1], pp[:, 0] * ii[:, 0], pp[:, 1], pp[:, 2] * ii[:, 0], pp[:, 2] * ii[:, 1]], 1)
        pg = prob.detach() if a.consistency_detach == 'global' else prob
        qq = q.detach() if a.consistency_detach == 'recon' else q
        m = (pg + qq) / 2; lg = lambda t: t.clamp_min(1e-8).log()
        js = .5 * ((pg * (lg(pg) - lg(m))).sum(1) + (qq * (lg(qq) - lg(m))).sum(1)).mean()
        loss = loss + a.consistency_weight * js
    return loss


@torch.no_grad()
def predict(model, dl, device):
    model.eval(); ys, ps = [], []
    for x, y in dl:
        g = model({k: v.to(device) for k, v in x.items()})[0]
        ps.append(class_probs(g, model.special).cpu().numpy()); ys.extend(y.tolist())
    return np.array(ys), np.concatenate(ps)


def metrics(y, p):
    pr = p.argmax(1)
    return {'accuracy': accuracy_score(y, pr), 'macro_f1': f1_score(y, pr, labels=range(K), average='macro', zero_division=0),
            'weighted_f1': f1_score(y, pr, labels=range(K), average='weighted', zero_division=0), 'ordinal_mae': mean_absolute_error(y, pr),
            'quadratic_kappa': cohen_kappa_score(y, pr, weights='quadratic'), 'severe_error_rate': float((np.abs(y - pr) >= 3).mean())}


def save_evaluation(y, p, dest, labels):
    dest.mkdir(exist_ok=True, parents=True)
    pd.DataFrame({'y_true': y, 'y_pred': p.argmax(1), **{f'p_{j}': p[:, j] for j in range(K)}}).to_csv(dest / 'predictions.csv', index=False)
    pd.DataFrame(classification_report(y, p.argmax(1), labels=list(range(K)), target_names=labels, output_dict=True, zero_division=0)).T.to_csv(dest / 'classification_report.csv')
    cm = confusion_matrix(y, p.argmax(1), labels=list(range(K)))
    fig, ax = plt.subplots(figsize=(7, 6)); im = ax.imshow(cm, cmap='Blues')
    ax.set(xticks=range(K), yticks=range(K), xticklabels=labels, yticklabels=labels, xlabel='Predicted', ylabel='True')
    plt.setp(ax.get_xticklabels(), rotation=40, ha='right')
    for r in range(K):
        for c in range(K): ax.text(c, r, str(cm[r, c]), ha='center', va='center', color='white' if cm[r, c] > cm.max() / 2 else 'black')
    fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(dest / 'confusion.png', dpi=300); fig.savefig(dest / 'confusion.pdf'); plt.close(fig)
    return metrics(y, p)


def macro_f1_fast(y, pr):
    cm = np.bincount(y * K + pr, minlength=K * K).reshape(K, K).astype(float)
    tp = np.diag(cm); den = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0)))


def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    return adj


def paired_statistics(root, te, variants, seeds, B, baseline='ce', rng_seed=2026):
    """Paired cluster bootstrap (identical resampled test groups for all models), per seed and seed-averaged,
    plus seed-level Wilcoxon/t-test and Holm correction across variants."""
    rng = np.random.default_rng(rng_seed)
    groups = [np.array(v) for v in te.reset_index(drop=True).groupby('key', sort=False).indices.values()]
    P = {(v, s): pd.read_csv(root / f'{v}_{s}' / 'predictions.csv') for v in variants for s in seeds}
    y = P[(baseline, seeds[0])].y_true.to_numpy().astype(int)
    pred = {k: d.y_pred.to_numpy().astype(int) for k, d in P.items()}
    keys = list(pred); F = np.zeros((len(keys), B)); idx = {k: n for n, k in enumerate(keys)}
    for b in range(B):
        ix = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        for k in keys: F[idx[k], b] = macro_f1_fast(y[ix], pred[k][ix])
    obs = {k: macro_f1_fast(y, pred[k]) for k in keys}
    rows, avg_rows = [], []
    for v in [v for v in variants if v != baseline]:
        dsum = np.zeros(B); osum = 0
        for s in seeds:
            d = F[idx[(v, s)]] - F[idx[(baseline, s)]]; dsum += d; osum += obs[(v, s)] - obs[(baseline, s)]
            lo, hi = np.quantile(d, [.025, .975]); pv = min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))
            rows.append(dict(variant=v, seed=s, diff=obs[(v, s)] - obs[(baseline, s)], ci_low=lo, ci_high=hi, p_boot=pv))
        d = dsum / len(seeds); lo, hi = np.quantile(d, [.025, .975])
        sd = np.array([obs[(v, s)] - obs[(baseline, s)] for s in seeds])
        wil = stats.wilcoxon(sd).pvalue if len(sd) >= 5 and np.any(sd != 0) else np.nan
        tt = stats.ttest_1samp(sd, 0).pvalue if len(sd) >= 2 else np.nan
        avg_rows.append(dict(variant=v, n_seeds=len(seeds), mean_diff=osum / len(seeds), ci_low=lo, ci_high=hi,
                             p_boot=min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())), p_seed_ttest=tt, p_seed_wilcoxon=wil,
                             seeds_positive=int((sd > 0).sum())))
    A = pd.DataFrame(avg_rows)
    if len(A): A['p_boot_holm'] = holm(A.p_boot.values); A['p_seed_ttest_holm'] = holm(A.p_seed_ttest.fillna(1).values)
    pd.DataFrame(rows).to_csv(root / 'paired_bootstrap_per_seed.csv', index=False)
    A.to_csv(root / 'paired_bootstrap_seed_averaged.csv', index=False)
    return A


def run_one(a, root, fit, val, te, tok, device, variant, seed):
    seed_all(seed); dest = root / f'{variant}_{seed}'; dest.mkdir(exist_ok=True)
    tr_dl = loader(fit, tok, a, True, seed); va_dl = loader(val, tok, a); te_dl = loader(te, tok, a)
    model = Model(a.encoder, variant).to(device)
    if model.special == 'coral':
        hp = list(model.coral_fc.parameters()) + [model.coral_b]
        opt = torch.optim.AdamW([{'params': model.encoder.parameters(), 'lr': a.lr}, {'params': hp, 'lr': 1e-3, 'weight_decay': 0.0}], weight_decay=a.weight_decay)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    total = len(tr_dl) * a.epochs
    sch = get_linear_schedule_with_warmup(opt, int(a.warmup * total), total) if not a.no_scheduler else None
    best, stale, hist = -1, 0, []
    for ep in range(a.epochs):
        model.train(); run = 0
        for x, y in tr_dl:
            x = {k: v.to(device) for k, v in x.items()}; y = y.to(device)
            opt.zero_grad(set_to_none=True); loss = objective(model(x), y, variant, a); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if sch: sch.step()
            run += loss.item() * len(y)
        vy, vp = predict(model, va_dl, device); sc = metrics(vy, vp)['macro_f1']
        hist.append(dict(epoch=ep + 1, loss=run / len(fit), validation_macro_f1=sc)); print(variant, seed, hist[-1], flush=True)
        if sc > best: best, stale = sc, 0; torch.save(model.state_dict(), dest / 'best.pt')
        else: stale += 1
        if stale >= a.patience: break
    pd.DataFrame(hist).to_csv(dest / 'history.csv', index=False)
    model.load_state_dict(torch.load(dest / 'best.pt', map_location=device, weights_only=True))
    y, p = predict(model, te_dl, device); r = save_evaluation(y, p, dest, a.labels)
    if not a.keep_checkpoints: (dest / 'best.pt').unlink()
    del model, opt
    if device.type == 'cuda': torch.cuda.empty_cache()
    return dict(model=variant, seed=seed, best_validation_macro_f1=best, best_epoch=int(np.argmax([h['validation_macro_f1'] for h in hist]) + 1), **r)


def main(a):
    root = Path(a.output); root.mkdir(parents=True, exist_ok=True)
    (root / 'config.json').write_text(json.dumps(vars(a), indent=2))
    import transformers, sklearn, scipy
    (root / 'environment.json').write_text(json.dumps({'python': platform.python_version(), 'torch': torch.__version__, 'transformers': transformers.__version__,
        'sklearn': sklearn.__version__, 'numpy': np.__version__, 'pandas': pd.__version__, 'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}, indent=2))
    fit, val, te = prepare(a, root)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if a.require_cuda and device.type != 'cuda': raise RuntimeError('CUDA requested but unavailable')
    if a.aggregate_only or a.stats_only:
        aggregate(a, root, te); return
    tok = AutoTokenizer.from_pretrained(a.encoder)
    if not a.skip_tfidf and not (root / 'tfidf' / 'predictions.csv').exists():
        lin = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True), LogisticRegression(max_iter=2000, C=1.0))
        lin.fit(fit.text, fit.y); save_evaluation(te.y.to_numpy(), lin.predict_proba(te.text), root / 'tfidf', a.labels)
    for seed in a.seeds:
        for v in a.variants:
            d = root / f'{v}_{seed}'
            if (d / 'predictions.csv').exists() and a.resume: continue
            r = run_one(a, root, fit, val, te, tok, device, v, seed)
            pd.DataFrame([r]).to_csv(d / 'run_metrics.csv', index=False)
    if not a.no_aggregate: aggregate(a, root, te)


def aggregate(a, root, te):
    rows = []
    for v in ['tfidf'] + a.variants:
        for s in ([-1] if v == 'tfidf' else a.seeds):
            f = root / (v if v == 'tfidf' else f'{v}_{s}') / 'predictions.csv'
            if f.exists():
                pr = pd.read_csv(f); m = metrics(pr.y_true.to_numpy(), pr[[f'p_{j}' for j in range(K)]].to_numpy())
                h = root / f'{v}_{s}' / 'history.csv'
                if h.exists(): hh = pd.read_csv(h); m['best_validation_macro_f1'] = hh.validation_macro_f1.max(); m['best_epoch'] = int(hh.validation_macro_f1.idxmax() + 1)
                rows.append(dict(model=v, seed=s, **m))
    sc = pd.DataFrame(rows); sc.to_csv(root / 'metrics.csv', index=False); nr = sc[sc.seed != -1]
    cols = list(metrics(np.arange(K), np.eye(K)).keys())
    nr.groupby('model')[cols].agg(['mean', 'std']).to_csv(root / 'summary.csv')
    s = nr.groupby('model').macro_f1.agg(['mean', 'std']).fillna(0)
    fig, ax = plt.subplots(figsize=(9, 4)); ax.bar(s.index, s['mean'], yerr=s['std'], capsize=4)
    ax.set(ylabel='Test macro-F1', ylim=(max(0, s['mean'].min() - .1), min(1, s['mean'].max() + .08))); plt.setp(ax.get_xticklabels(), rotation=25)
    fig.tight_layout(); fig.savefig(root / 'ablation.png', dpi=300); fig.savefig(root / 'ablation.pdf'); plt.close(fig)
    done = [v for v in a.variants if all((root / f'{v}_{s}' / 'predictions.csv').exists() for s in a.seeds)]
    if 'ce' in done and len(done) > 1:
        print(paired_statistics(root, te, done, a.seeds, a.bootstrap).to_string())
    print('Aggregation done.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--train', required=True); p.add_argument('--test', default=None); p.add_argument('--test_size', type=float, default=.2)
    p.add_argument('--text_col', default='OriginalTweet'); p.add_argument('--label_col', default='Sentiment')
    p.add_argument('--labels', nargs=5, default=DEFAULT_LABELS, help='5 labels ordered from most negative to most positive')
    p.add_argument('--output', default='runs_ofsc'); p.add_argument('--encoder', default='FacebookAI/roberta-base',
        help='e.g. vinai/bertweet-base, digitalepidemiologylab/covid-twitter-bert-v2, FacebookAI/roberta-base')
    p.add_argument('--variants', nargs='+', choices=list(VARIANTS), default=['ce', 'ordinal', 'factorized', 'no_consistency', 'full', 'emd', 'coral'])
    p.add_argument('--seeds', nargs='+', type=int, default=[13, 42, 87, 101, 202, 303, 404, 505])
    p.add_argument('--epochs', type=int, default=8); p.add_argument('--patience', type=int, default=3)
    p.add_argument('--batch_size', type=int, default=16); p.add_argument('--max_length', type=int, default=128)
    p.add_argument('--lr', type=float, default=2e-5); p.add_argument('--weight_decay', type=float, default=.01)
    p.add_argument('--no_scheduler', action='store_true'); p.add_argument('--warmup', type=float, default=.06)
    p.add_argument('--val_size', type=float, default=.15); p.add_argument('--split_seed', type=int, default=2026)
    p.add_argument('--ordinal_weight', type=float, default=.5); p.add_argument('--aux_weight', type=float, default=.2)
    p.add_argument('--consistency_weight', type=float, default=.1)
    p.add_argument('--consistency_detach', choices=['none', 'global', 'recon'], default='none')
    p.add_argument('--bootstrap', type=int, default=2000); p.add_argument('--require_cuda', action='store_true')
    p.add_argument('--keep_checkpoints', action='store_true'); p.add_argument('--resume', action='store_true')
    p.add_argument('--stats_only', action='store_true'); p.add_argument('--aggregate_only', action='store_true', help='rebuild metrics/summary/figures/statistics from saved predictions')
    p.add_argument('--skip_tfidf', action='store_true'); p.add_argument('--no_aggregate', action='store_true')
    main(p.parse_args())
