#!/usr/bin/env bash
# Additional studies on one existing run. Use the archived names or run-llm.sh's layout.
set -euo pipefail
cd "$(dirname "$0")/.."
run=${1:?Usage: bash scripts/run-study.sh RUN_DIRECTORY}
unset JEV_OFFLOAD_STUDENT JEV_LAYERWISE_INFERENCE  # CUDA graph benchmarks require resident weights.
data="$run/data"
first=round-1
ledger=governance
dest="$run"
cfg="$run/config.json"
if [[ "$run" -ef runs/gpu2 ]]; then
    first=governed-9b-adapted
    ledger=labels-strict
    cfg=llm.json
    dest=reports/reviewer-audit
fi
candidate=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' "$run/round-selection/selection.json")
model="$run/$candidate"
read_record() {
    python -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"
}
validation_batch=$(read_record "$cfg" eval_batch_size)
if [[ "$run" -ef runs/gpu2 ]]; then validation_batch=8; fi
precision=(bf16)
for p in int4 fp8; do
    if [[ -f "$model-$p-test/report.json" || -f "$run/$p-test/report.json" ]]; then
        precision+=("$p")
    fi
done
# The optional feedback comparison has a separate gate. It never replaces an
# experiment's selected LoRA model or inherits the old model's operating policy.
python -m risk_funnel.llm.feedback --config "$cfg" --data "$data" --model "$run/$first" \
    --governance "$run/$ledger" --out "$run/feedback-loop" --rounds 3 --batch-size 8 --holdouts
python -m risk_funnel.llm.fast_update --data "$data" --model "$run/$first" \
    --governance "$run/$ledger" --out "$run/fast-feedback"
python -m scripts.development_scores --model "$model" --data "$data" --batch "$validation_batch" --precision "${precision[@]}"
python -m risk_funnel.llm.robustness --run "$run" --save
python -m scripts.adapted_cascade --run "$run" --save
python -m scripts.adapted_cascade --run "$run" --verify

for size in 2b 4b; do
    python -m scripts.matched_students --config "$cfg" --run "$run" --reference "$first" \
        --governance "$ledger" --size "$size"
done
python -m scripts.zero_shot --run "$run" --reference "$first" --out "$dest/zero-shot.json"
small="$run/governed-2b-adapted"
if [[ ! -d "$small" ]]; then small="$run/governed-2b"; fi
python -m scripts.benchmark_cascade --data "$data" --model "$small" \
    --budget 1 --graph-width 192 --wait-ms 0 --batch-size 1 --samples 100 --clients 1 \
    --compare-eager --compare-solve --out "$dest/graph-2b.json"

for direct in "$small" "${small/governed-2b/governed-4b}" "$run/$first"; do
    python -m scripts.audit_serving --dual-graph "$direct" --save
done

policy="$dest/policy.json"
prices=(--cny-per-hour "${CNY_PER_HOUR:-4}" --fp-cny "${FP_CNY:-0.01}" --fn-cny "${FN_CNY:-0.05}"
        --min-recall "${MIN_RECALL:-0.95}" --min-precision "${MIN_PRECISION:-0.8}"
        --max-budget "${MAX_BUDGET:-0.20}" --max-fpr "${MAX_FPR:-0.03}" --max-gib "${MAX_GIB:-24}")
python -m risk_funnel.llm.cost --data "$data" --model "$model" --config "$cfg" \
    --precision "${precision[@]}" --out "$policy" --with-recall "${prices[@]}"
head="$run/feedback-loop/$(read_record "$run/feedback-loop/study.json" selected)"
if [[ ! "$head" -ef "$model" ]]; then
    python -m scripts.development_scores --data "$data" --model "$head" --batch "$validation_batch" \
        --precision "${precision[@]}"
    python -m risk_funnel.llm.cost --data "$data" --model "$head" --config "$cfg" --infer-routed \
        --precision "${precision[@]}" --out "$run/feedback-loop/policy.json" --with-recall "${prices[@]}"
fi
graph=()
if python -c 'import json,sys; p=json.load(open(sys.argv[1]))["selected"]; sys.exit(not (p["budget"] and p["precision"]=="bf16"))' "$policy"; then
    graph=(--graph-width 192 --compare-eager --compare-solve)
fi
test_size=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["splits"]["test"]["count"])' "$data/manifest.json")
python -m scripts.benchmark_cascade --data "$data" --model "$model" --policy "$policy" \
    "${graph[@]}" --samples "$test_size" --clients 1 8 32 --out "$dest/cascade-http.json"
recall_benchmark() {
    python -m scripts.benchmark_cascade --data "$data" --model "$1" --policy "$2" --recall-priority \
        --samples "$test_size" --clients 1 2 8 --compare-batching 8 150 --out "$dest/cascade-http.json"
}
recall_benchmark "$model" "$policy"
if [[ ! "$head" -ef "$model" ]]; then
    recall_benchmark "$head" "$run/feedback-loop/policy.json"
fi
python -m scripts.verify_study --run "$run"
python - "$policy" <<'PY'
import json
import sys
with open(sys.argv[1]) as source:
    result = json.load(source)
print("Local SMS replay, cost priority", result["acceptance"], "recall priority", result["recall_priority"]["acceptance"])
PY
