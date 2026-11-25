#!/usr/bin/env bash
# =============================================================================
# Judge (gpt-oss-20b, eval/judge.py) of answers that already exist: scores every answer of
# <PRED>_clean.jsonl and <PRED>_degraded.jsonl against the GT of the dataset (1-5 per
# question) and writes the mean score per task, clean and degraded side by side.
# Works for any answers in the GT format: InternVL (infer.sh) or the large VLMs (annotate/).
#
#   CLIPS_DIR=/path/to/dataset PRED=outputs/internvl3_2b_finetuned bash eval.sh
#
# Output in OUT_DIR (default <PRED>_judge/):
#   scores_clean.jsonl, scores_degraded.jsonl   score of every question
#   summary.txt                                 mean score per task, clean and degraded
# =============================================================================
set -euo pipefail

REPO="$(cd "$(dirname "$0")" && pwd)"
CLIPS_DIR=${CLIPS_DIR:?set CLIPS_DIR to the dataset directory}
PRED=${PRED:?set PRED, the answers prefix: <PRED>_clean.jsonl and <PRED>_degraded.jsonl}
OUT_DIR=${OUT_DIR:-${PRED}_judge}
JUDGE_MODEL=${JUDGE_MODEL:-openai/gpt-oss-20b}     # HF id or local directory
GPU=${GPU:-0}                                      # gpt-oss-20b fits in one GPU
GPU_MEM=${GPU_MEM:-}                               # e.g. 0.5 on a GPU shared with other jobs

export CUDA_VISIBLE_DEVICES="${GPU}"
MEM=(); [[ -n "${GPU_MEM}" ]] && MEM=(--gpu-memory-utilization "${GPU_MEM}")
mkdir -p "${OUT_DIR}"

for sub in clean degraded; do
    scores="${OUT_DIR}/scores_${sub}.jsonl"
    python "${REPO}/eval/judge.py" score --gt "${CLIPS_DIR}/diverse_${sub}.jsonl" \
        --pred "${PRED}_${sub}.jsonl" --out "${scores}" --judge-model "${JUDGE_MODEL}" "${MEM[@]}"
    # answers whose judgement ran out of tokens: judge them again with a larger budget
    n=$(python -c "import json,sys; print(sum(json.loads(l)['judge'] is None for l in open(sys.argv[1])))" "${scores}")
    if (( n > 0 )); then
        python "${REPO}/eval/judge.py" score --gt "${CLIPS_DIR}/diverse_${sub}.jsonl" \
            --pred "${PRED}_${sub}.jsonl" --out "${scores}" --judge-model "${JUDGE_MODEL}" \
            --only-missing --max-new-tokens 12000 "${MEM[@]}"
    fi
done

python "${REPO}/eval/judge.py" summary --clean "${OUT_DIR}/scores_clean.jsonl" \
    --degraded "${OUT_DIR}/scores_degraded.jsonl" --out "${OUT_DIR}/summary.txt"
