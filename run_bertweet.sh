set -e
export HF_HUB_OFFLINE=1
VARS="ce ordinal factorized no_consistency full emd coral"
COMMON="--train data/Corona_NLP_train.csv --test data/Corona_NLP_test.csv --text_col OriginalTweet --label_col Sentiment --encoder ./bertweet-base --variants $VARS --output runs/covid_bertweet --resume"
L=("Extremely Negative" "Negative" "Neutral" "Positive" "Extremely Positive")
CUDA_VISIBLE_DEVICES=0 python run_ofsc_v2.py $COMMON --seeds 13 87 202 404 --labels "${L[@]}" --no_aggregate > logs_covid_bertweet_gpu0.txt 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 python run_ofsc_v2.py $COMMON --seeds 42 101 303 505 --labels "${L[@]}" --no_aggregate --skip_tfidf > logs_covid_bertweet_gpu1.txt 2>&1 &
P1=$!
wait $P0 $P1
python run_ofsc_v2.py $COMMON --seeds 13 87 202 404 42 101 303 505 --labels "${L[@]}" --aggregate_only | tee logs_covid_bertweet_stats.txt
