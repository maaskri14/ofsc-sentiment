#!/usr/bin/env bash
# 2 GPUs: one independent worker per GPU (each takes half of the seeds), then one aggregation + paired statistics.
# Usage: bash run_all.sh            (all experiments)   |  PHASE1=1 bash run_all.sh  (reduced pilot)
set +e
SEEDS_A="13 87 202 404"; SEEDS_B="42 101 303 505"
VARS="ce ordinal factorized no_consistency full emd coral"
if [ -n "$PHASE1" ]; then SEEDS_A="13 87 202"; SEEDS_B="42 101"; VARS="ce factorized full coral"; fi
python download_data.py

# name | encoder | train | test | text_col | label_col | labels
run_exp () {
  NAME=$1; ENC=$2; TR=$3; TE=$4; TXT=$5; LAB=$6; shift 6; LABELS=("$@")
  COMMON="--train $TR --test $TE --text_col $TXT --label_col $LAB --encoder $ENC --variants $VARS --output runs/$NAME --resume"
  CUDA_VISIBLE_DEVICES=0 python run_ofsc_v2.py $COMMON --seeds $SEEDS_A --labels "${LABELS[@]}" --no_aggregate > logs_${NAME}_gpu0.txt 2>&1 &
  P0=$!
  CUDA_VISIBLE_DEVICES=1 python run_ofsc_v2.py $COMMON --seeds $SEEDS_B --labels "${LABELS[@]}" --no_aggregate --skip_tfidf > logs_${NAME}_gpu1.txt 2>&1 &
  P1=$!
  wait $P0 $P1
  python run_ofsc_v2.py $COMMON --seeds $SEEDS_A $SEEDS_B --labels "${LABELS[@]}" --aggregate_only | tee logs_${NAME}_stats.txt
}
COVID=("Extremely Negative" "Negative" "Neutral" "Positive" "Extremely Positive")
SST=("very negative" "negative" "neutral" "positive" "very positive")
YELP=("1 star" "2 star" "3 star" "4 star" "5 star")
mkdir -p runs
# E1: main COVID, RoBERTa     E2: COVID, BERTweet     E3: COVID, COVID-Twitter-BERT
run_exp covid_roberta  FacebookAI/roberta-base data/Corona_NLP_train.csv data/Corona_NLP_test.csv OriginalTweet Sentiment "${COVID[@]}"
# run_exp covid_bertweet vinai/bertweet-base data/Corona_NLP_train.csv data/Corona_NLP_test.csv OriginalTweet Sentiment "${COVID[@]}"
run_exp covid_ctbert   digitalepidemiologylab/covid-twitter-bert-v2 data/Corona_NLP_train.csv data/Corona_NLP_test.csv OriginalTweet Sentiment "${COVID[@]}"
# E4/E5: independent corpora (generalization)
run_exp sst5_roberta   FacebookAI/roberta-base data/sst5_train.csv data/sst5_test.csv text label "${SST[@]}"
run_exp yelp5_roberta  FacebookAI/roberta-base data/yelp5_train.csv data/yelp5_test.csv text label "${YELP[@]}"
