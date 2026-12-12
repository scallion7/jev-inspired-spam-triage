#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: bash scripts/run-llm.sh RUN_DIRECTORY" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
run=$1
# Host-backed training and GPU-resident inference have different placement requirements.
train_offload=${JEV_OFFLOAD_STUDENT:-0}
unset JEV_OFFLOAD_STUDENT
quant_precision=${QUANT_PRECISION:-int4}
if [[ ${WITH_FP8:-0} == 1 && -z ${QUANT_PRECISION:-} ]]; then quant_precision=fp8; fi
case "$quant_precision" in
    int4|fp8|none) ;;
    *) echo "QUANT_PRECISION must be int4, fp8 or none" >&2; exit 2 ;;
esac
mkdir -p "$(dirname "$run")"
mkdir "$run"
ln -sr "${LLM_CONFIG:-llm.json}" "$run/config.json"
jev() {
    echo "Running $*"
    python -m risk_funnel.llm --config "$run/config.json" "$@"
}

judge_args=()
govern_args=()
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

teacher_args=("${judge_args[@]}")
if [[ ${TEACHER_LAYER_GROUP_ROWS:-} ]]; then
    teacher_args=(--shard --gpu-memory-gib "${TEACHER_GPU_GIB:-21}" --layer-group-rows "$TEACHER_LAYER_GROUP_ROWS")
fi
if [[ ${STRICT_CONSENSUS:-0} == 1 ]]; then govern_args+=(--require-order-agreement); fi

data="$run/data"
ledger="$run/governance"
jev prepare --out "$data"
jev vote --role teacher --data "$data" --out "$run/teacher" "${teacher_args[@]}"
jev vote --role reviewer --data "$data" --out "$run/reviewer" "${judge_args[@]}"
jev govern --data "$data" --teacher "$run/teacher" --reviewer "$run/reviewer" --out "$ledger" "${govern_args[@]}"
JEV_OFFLOAD_STUDENT="$train_offload" jev train --data "$data" --governance "$ledger" --out "$run/round-1" "${train_args[@]}"
jev mine --data "$data" --governance "$ledger" --model "$run/round-1" --out "$run/feedback"
selected=$(python -c 'import json, sys; print(len(json.load(open(sys.argv[1]))["selected"]))' "$run/feedback/selection.json")
rounds=(round-1)
selection_args=(--first "$run/round-1")
if (( selected > 0 )); then
    JEV_OFFLOAD_STUDENT="$train_offload" jev train --data "$data" --governance "$ledger" --feedback "$run/feedback" \
        --out "$run/round-2" "${train_args[@]}"
    rounds+=(round-2)
    selection_args+=(--retrained "$run/round-2")
fi
for round in "${rounds[@]}"; do
    jev validate --data "$data" --model "$run/$round" --out "$run/$round-validation"
done
jev select-round --data "$data" "${selection_args[@]}" --out "$run/round-selection"
candidate=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["selected"])' "$run/round-selection/selection.json")

for round in "${rounds[@]}"; do
    for split in "${splits[@]}"; do
        jev evaluate --data "$data" --model "$run/$round" --split "$split" --out "$run/$round-$split"
        if [[ $round == round-2 ]]; then
            jev compare --data "$data" --split "$split" --left "$run/round-1-$split" \
                --right "$run/round-2-$split" --out "$run/feedback-delta-$split"
        fi
    done
done
jev funnel --data "$data" --model "$run/$candidate" --out "$run/bf16-funnel" "${price_args[@]}"
if [[ $quant_precision != none ]]; then
    for split in "${splits[@]}"; do
        jev evaluate --data "$data" --model "$run/$candidate" --precision "$quant_precision" \
            --split "$split" --out "$run/$quant_precision-$split"
        jev compare --data "$data" --split "$split" --left "$run/$candidate-$split" \
            --right "$run/$quant_precision-$split" --out "$run/precision-delta-$split"
    done
    jev funnel --data "$data" --model "$run/$candidate" --precision "$quant_precision" \
        --out "$run/$quant_precision-funnel" "${price_args[@]}"
    jev compare-funnels --left "$run/bf16-funnel" --right "$run/$quant_precision-funnel" \
        --out "$run/precision-delta-funnel"
fi
if [[ ${EXTENDED_STUDY:-0} == 1 ]]; then
    bash scripts/run-study.sh "$run"
fi
echo "Reports: $run    Inference artifact: $run/$candidate"
