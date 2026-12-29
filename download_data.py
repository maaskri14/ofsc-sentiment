"""Prepare the 3 corpora as CSV files in ./data (text,label columns, 5 ordered classes).
 1) COVID: Kaggle 'datatattle/covid-19-nlp-text-classification' -> Corona_NLP_train.csv / Corona_NLP_test.csv
    (kaggle CLI + ~/.kaggle/kaggle.json, or download manually from the Kaggle page and put both files in ./data)
 2) SST-5: Hugging Face 'SetFit/sst5'
 3) Yelp-5: Hugging Face 'Yelp/yelp_review_full' (subsampled: 50k train / 10k test)
"""
import subprocess, zipfile, sys
from pathlib import Path
import pandas as pd
D = Path('data'); D.mkdir(exist_ok=True)

def covid():
    if (D/'Corona_NLP_train.csv').exists(): return
    try:
        subprocess.check_call(['kaggle','datasets','download','-d','datatattle/covid-19-nlp-text-classification','-p',str(D)])
        for z in D.glob('*.zip'): zipfile.ZipFile(z).extractall(D)
    except Exception as e:
        sys.exit('Download COVID files manually from https://www.kaggle.com/datasets/datatattle/covid-19-nlp-text-classification '
                 'and place Corona_NLP_train.csv and Corona_NLP_test.csv in ./data  (%r)' % e)

def hf():
    from datasets import load_dataset
    s = load_dataset('SetFit/sst5'); names = ['very negative','negative','neutral','positive','very positive']
    tr = pd.concat([s['train'].to_pandas(), s['validation'].to_pandas()]); te = s['test'].to_pandas()
    for n, d in [('sst5_train', tr), ('sst5_test', te)]:
        d.assign(label=d.label.map(dict(enumerate(names))))[['text','label']].to_csv(D/f'{n}.csv', index=False)
    y = load_dataset('Yelp/yelp_review_full'); st = [f'{i} star' for i in range(1,6)]
    for n, d, k in [('yelp5_train', y['train'].to_pandas(), 50000), ('yelp5_test', y['test'].to_pandas(), 10000)]:
        d = d.groupby('label').sample(n=k//5, random_state=2026)
        d.assign(label=d.label.map(dict(enumerate(st))))[['text','label']].to_csv(D/f'{n}.csv', index=False)

if __name__ == '__main__':
    covid(); hf(); print(sorted(p.name for p in D.glob('*.csv')))
