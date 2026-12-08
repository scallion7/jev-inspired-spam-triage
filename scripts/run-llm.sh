#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: bash scripts/run-llm.sh RUN_DIRECTORY" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
run=$1
mkdir -p "$(dirname "$run")"
mkdir "$run"
cp "${LLM_CONFIG:-llm.json}" "$run/config.json"
jev() {
    echo "Running $*"
    python -m risk_funnel.llm --config "$run/config.json" "$@"
}

judge_args=()
train_args=()
price_args=()
splits=(test video_holdout)
if [[ ${SHARD_JUDGES:-0} == 1 ]]; then judge_args+=(--shard); fi
if [[ ${ADAPT_COMMENTS:-0} == 1 ]]; then
    train_args+=(--adapt-comments)
else
    splits+=(external)
fi
if [[ -n ${CNY_PER_HOUR:-} ]]; then price_args+=(--cny-per-hour "$CNY_PER_HOUR"); fi

data="$run/data"
ledger="$run/governance"
jev prepare --out "$data"
for role in teacher reviewer; do
    jev vote --role "$role" --data "$data" --out "$run/$role" "${judge_args[@]}"
done
jev govern --data "$data" --teacher "$run/teacher" --reviewer "$run/reviewer" --out "$ledger"
jev train --data "$data" --governance "$ledger" --out "$run/round-1" "${train_args[@]}"
for split in "${splits[@]}"; do
    jev evaluate --data "$data" --model "$run/round-1" --split "$split" --out "$run/round-1-$split"
done
jev mine --data "$data" --governance "$ledger" --model "$run/round-1" --out "$run/feedback"
selected=$(python -c 'import json, sys; print(len(json.load(open(sys.argv[1]))["selected"]))' "$run/feedback/selection.json")
candidate=round-1
if (( selected > 0 )); then
    candidate=round-2
    jev train --data "$data" --governance "$ledger" --feedback "$run/feedback" \
        --out "$run/$candidate" "${train_args[@]}"
    for split in "${splits[@]}"; do
        jev evaluate --data "$data" --model "$run/$candidate" --split "$split" --out "$run/$candidate-$split"
        jev compare --data "$data" --split "$split" --left "$run/round-1-$split" \
            --right "$run/$candidate-$split" --out "$run/feedback-delta-$split"
    done
fi
jev funnel --data "$data" --model "$run/$candidate" --out "$run/bf16-funnel" "${price_args[@]}"
if [[ ${WITH_FP8:-0} == 1 ]]; then
    for split in "${splits[@]}"; do
        jev evaluate --data "$data" --model "$run/$candidate" --precision fp8 \
            --split "$split" --out "$run/fp8-$split"
        jev compare --data "$data" --split "$split" --left "$run/$candidate-$split" \
            --right "$run/fp8-$split" --out "$run/precision-delta-$split"
    done
    jev funnel --data "$data" --model "$run/$candidate" --precision fp8 \
        --out "$run/fp8-funnel" "${price_args[@]}"
fi
echo "Reports: $run    Inference artifact: $run/$candidate"
