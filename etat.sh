#!/usr/bin/env bash
cd ~/projetcovid2/OFSC_COVID_research_package/code2
echo "=== $(date '+%d/%m %H:%M') ==="
for n in sst5_roberta yelp5_roberta covid_bertweet; do
  c=$(ls runs/$n/*/predictions.csv 2>/dev/null | wc -l)
  echo "$n : $c / 57"
done
echo "--- processus ---"
ps -eo pid,etime,args | grep run_ofsc_v2 | grep -v grep | sed -E 's/.*--train ([^ ]+).*--output ([^ ]+).*/\1 -> \2/' | head
echo "--- dernieres lignes ---"
for f in logs_sst5_roberta_gpu*.txt logs_yelp5_roberta_gpu*.txt; do
  [ -f "$f" ] && { echo "$f :"; grep -a "'epoch'" "$f" | tail -n 1; }
done
