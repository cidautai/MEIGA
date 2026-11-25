#!/usr/bin/env bash
# =============================================================================
# Inference of a VLM on the test split (vlms/infer.py): one process per GPU, each on a shard of the
# test clips, then the shards are merged into one JSONL per subset:
#   <OUT_DIR>/<NAME>_clean.jsonl  and  <OUT_DIR>/<NAME>_degraded.jsonl
# in the GT format, ready for eval.sh (PRED=<OUT_DIR>/<NAME>). Relaunching resumes.
#
#   MODEL=internvl3-2b CLIPS_DIR=data/MEIGA bash infer.sh                                     # base model
#   MODEL=internvl3-2b WEIGHTS=weights/internvl3-2b-ft FINETUNED=1 CLIPS_DIR=data/MEIGA bash infer.sh
#
# MODEL: internvl3-2b | qwen3.5-2b | cosmos-reason2-2b | gemma-4-e2b | qwen-drive-4b | lfm3-vl-2b | ministral-3-3b
# WEIGHTS: the model's weights (default: the base model, downloaded from Hugging Face)
# FINETUNED=1: a fine-tuned model (base models get a degradation warning on degraded clips)
# =============================================================================
set -euo pipefail

REPO="$(cd "$(dirname "$0")" && pwd)"

MODEL=${MODEL:?set MODEL (internvl3-2b, qwen3.5-2b, cosmos-reason2-2b, gemma-4-e2b, qwen-drive-4b, lfm3-vl-2b, ministral-3-3b)}
CLIPS_DIR=${CLIPS_DIR:?set CLIPS_DIR to the dataset directory}
WEIGHTS=${WEIGHTS:-}
FINETUNED=${FINETUNED:-0}
NAME=${NAME:-${MODEL}$( [[ "${FINETUNED}" == 1 ]] && echo _finetuned || true )}
OUT_DIR=${OUT_DIR:-${REPO}/outputs}
GPUS=${GPUS:-0}                             # one process per GPU, e.g. 0,1,2,3

ARGS=(--clips "${CLIPS_DIR}" --out-dir "${OUT_DIR}" --name "${NAME}")
EXTRA=()
[[ -n "${WEIGHTS}" ]] && EXTRA+=(--weights "${WEIGHTS}")
[[ "${FINETUNED}" == 1 ]] && EXTRA+=(--finetuned)

IFS=',' read -ra GPU_LIST <<< "${GPUS}"
N=${#GPU_LIST[@]}
pids=()
for k in "${!GPU_LIST[@]}"; do
    CUDA_VISIBLE_DEVICES="${GPU_LIST[$k]}" python "${REPO}/vlms/infer.py" "${MODEL}" "${ARGS[@]}" "${EXTRA[@]}" \
        --shard "${k}/${N}" "$@" &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "${p}"; done

python "${REPO}/vlms/infer.py" "${MODEL}" "${ARGS[@]}" --merge
