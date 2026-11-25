#!/usr/bin/env python3
"""
LLM judge of the benchmark: scores each answer of a VLM against the ground-truth (GT)
answer of the dataset, from 1 to 5, with gpt-oss-20b and a per-task rubric.

Everything that defines the judge lives in this file: the prompt (Prometheus-2 absolute
grading format), one rubric per task, the score parser and the judge model / sampling.

Input files (one JSONL per subset, one line per clip; predictions and GT share the format):
  {"clip": "<stem>.mp4", "answer": {"qa_pairs": [{"task_type": ..., "question": ..., "answer": ...}, ...]}}
Each predicted answer is paired with the GT answer of the same clip and question.

  # 1) score the predictions of one subset (one GPU)
  python eval/judge.py score --gt <gt_clean.jsonl> --pred <pred_clean.jsonl> --out scores_clean.jsonl
  # 2) mean score (1-5) per task, clean and degraded side by side -> summary.txt
  python eval/judge.py summary --clean scores_clean.jsonl --degraded scores_degraded.jsonl --out summary.txt
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
from pathlib import Path

JUDGE_MODEL = "openai/gpt-oss-20b"
MAX_MODEL_LEN = 16384
MAX_NEW_TOKENS = 4096  # judge reasoning + verdict; truncated outputs get no score

# ---- Judge prompt and per-task rubrics -------------------------------------------------

ABS_SYSTEM_PROMPT = ("You are a fair judge assistant tasked with providing clear, "
                     "objective feedback based on specific criteria, ensuring each "
                     "assessment reflects the absolute standards set for performance.")


ABS_PROMPT = """###Task Description:
An instruction (might include an Input inside it), a response to evaluate, a reference answer that gets a score of 5, and a score rubric representing an evaluation criteria are given.
1. Write a detailed feedback that assesses the quality of the response strictly based on the given score rubric, not evaluating in general.
2. After writing a feedback, write a score that is an integer between 1 and 5. You should refer to the score rubric.
3. The output format should look as follows: "Feedback: (write a feedback for criteria) [RESULT] (an integer number between 1 and 5)"
4. Please do not generate any other opening, closing, and explanations.

###The instruction to evaluate:
{instruction}

###Response to evaluate:
{response}

###Reference Answer (Score 5):
{reference}

###Score Rubrics:
{rubric}

###Feedback:"""


TASK_RUBRICS = {
    "counting": """[How well does the response's count match the reference? The reference may be a single number or a range (e.g. "6 or 7"), where any value inside the range is a match. Numbers in words count ("two"=2); "no"/"none"=0. Treat "at least N" as committing to the number N.]
Score 1: Off by three or more, OR gives no usable count (no number / unrelated).
Score 2: Off by two.
Score 3: Off by one.
Score 4: Correct count but hedged/imprecise (e.g. "at least 5" for reference 5, or a range like "5 to 6" overlapping the reference).
Score 5: Exactly the reference count (or a value inside the reference range).""",

    "existence": """[Does the response reach the SAME yes/no conclusion as the reference about whether the thing exists in the scene? Judge only the yes/no conclusion, not the extra details.]
Score 1: Clearly the OPPOSITE conclusion (says it exists when the reference says it doesn't, or vice versa).
Score 2: Leans toward the opposite conclusion.
Score 3: Ambiguous — does not clearly commit to yes or no.
Score 4: Same conclusion as the reference, but hedged/uncertain.
Score 5: Same yes/no conclusion as the reference, clearly stated.""",

    "spatial": """[Does the response place the object on the SAME side/position as the reference (left / right / both sides / center)?]
Score 1: Opposite or clearly wrong side (e.g. says right when the reference is left, or names a position not present in the reference).
Score 2: Mostly wrong position.
Score 3: Partially correct — names only ONE side when the reference says BOTH sides, or is ambiguous about the position.
Score 4: Same position as the reference, but hedged/imprecise.
Score 5: Exactly the same position as the reference (left / right / both / center).""",

    "motion_direction": """[Does the response describe the SAME motion as the reference? Most cases are approaching vs moving away, but some are moving forward vs stationary, faster vs slower, or a yes/no about the motion.]
Score 1: OPPOSITE motion (e.g. says approaching when the reference says moving away, or vice versa).
Score 2: Mostly wrong motion.
Score 3: Ambiguous, or only partially matches the reference motion.
Score 4: Same motion as the reference, but hedged/imprecise.
Score 5: Exactly the same motion as the reference.""",

    "event_order": """[Does the response identify the SAME event/object as the reference as the one that happens first? Wording may differ ("blue van" and "passing the blue van" refer to the same thing); what matters is that the key event/object coincides.]
Score 1: Identifies a clearly DIFFERENT event/object than the reference.
Score 2: Mostly points to a different event; only incidental overlap.
Score 3: Ambiguous — mentions both without committing, or only partially related.
Score 4: The same event/object as the reference, but hedged/uncertain about the ordering.
Score 5: The same event/object as the reference (wording may differ).""",

    "temporal_grounding": """[Does the response point to the SAME time as the reference? Two things matter: (a) the MOMENT — how close the stated time is to the reference; and (b) the WIDTH — whether it is tightly scoped or spans a large part of the clip.]
Score 1: Clearly the wrong moment, OR so wide it covers a large part of the clip.
Score 2: Noticeably off (more than 3 seconds away), or clearly too wide compared to the reference.
Score 3: Close but slightly off (about two seconds), or somewhat too wide compared to the reference.
Score 4: Right moment (within about a second), but a bit wider than the reference.
Score 5: Right moment (within about a second) AND tightly scoped (does not extend much beyond the reference).""",

    "attribute": """[Does the response give the SAME attribute (usually a color, sometimes a vehicle type) as the reference for the object asked about? Shades and spellings of the same color match ("grey"/"gray", "reddish-brown" for red, "black or dark gray" for dark grey); a different color name does not (orange is not red, silver is not dark grey, grey is not black, white is not silver). If the object has several colors, naming one of them is enough. If the reference accepts several options, any of them matches.]
Score 1: A different attribute than the reference, or says the object is not visible / the question cannot be answered.
Score 2: Mostly a different attribute; only incidental overlap.
Score 3: Mixes or hedges between the correct attribute and a different one (e.g. "green/yellow" or "blue and purple" when the reference is green / blue), or is too vague to check (e.g. "dark").
Score 4: The same attribute as the reference, stated with mild uncertainty but without offering a different one (e.g. "appears to be red").
Score 5: The same attribute as the reference (or one of its accepted options, or one of the object's colors).""",

    "hazards": """[Does the response reach the SAME conclusion as the reference about whether there is a potential hazard? The reference may mention notable elements (a curve, a car braking ahead, pedestrians on a side street, sun glare) and still conclude there is no real hazard. What matters is the conclusion and, when the reference names a hazard, that the response points to the same hazard or situation.]
Score 1: Opposite conclusion: claims a hazard when the reference says there is none (especially one not supported by the reference: weather, parked cars, a red light, signs), or says there is none when the reference describes one; or no usable answer.
Score 2: Mostly the opposite conclusion.
Score 3: Ambiguous, does not commit; or agrees there is a hazard but names a clearly different one.
Score 4: Same conclusion but hedged; or the reference says there is no hazard and the response only flags, as a mild caution, the same elements the reference mentions.
Score 5: Same conclusion as the reference; if a hazard is named, it is the same one. A bare "Yes"/"No" with the right conclusion counts.""",

    "ego_action": """[Does the response describe the SAME main maneuver(s) of the recording vehicle as the reference? Maneuvers: driving forward/straight (including following gentle curves of the road), turning left/right, changing lanes, overtaking, stopping, starting from a stop, going through a roundabout. Extra scene details (buildings, signs, other cars) do not matter; a maneuver that did not happen, or a wrong lane (e.g. "in the right lane" when the vehicle is in, or moves to, the left lane), does.]
KEY maneuvers are only: changing lanes, turning at an intersection or junction (or exiting a roundabout), overtaking, stopping, and starting from a stop. NOT key (they never make an answer wrong if omitted): following gentle curves of the road, slowing down, approaching a roundabout, a traffic light or a crosswalk, and passing intersections, crosswalks or bridges along the way. If the reference has several key maneuvers, mentioning the main one is enough. If the reference itself says that a maneuver is not clearly visible or that omitting it is not necessarily wrong, its omission is NOT an error.
Score 1: A different or opposite maneuver (turns right when it turns left, stationary when it moves, or invents a turn/overtake/lane change), places the vehicle in the wrong lane, or only "drives forward" when the reference's main maneuver is a key maneuver.
Score 2: Mostly wrong; misses the main key maneuver of the reference even if it describes the rest correctly.
Score 3: Too vague to check ("driving", "on the road").
Score 4: The main maneuver of the reference, but slightly imprecise or missing a non-key detail.
Score 5: The same maneuver(s) as the reference, with no wrong lane or invented maneuver. When the reference only says the vehicle drives forward / follows the road, any "drives forward/straight" answer is a 5.""",

    "traffic_signs": """[Does the response give the SAME meaning/content of the sign as the reference? Paraphrases and translations match ("no overtaking" = "prohibition to overtake", "tourist and sports center" = "centro turístico y deportivo"), and a more general description of the same sign is fine ("curve ahead" for "sharp right curve"). A different sign type, the opposite direction (left vs right), a wrong number or misread text is a mismatch. For speed limits the response must say it is a speed limit; a bare number is not enough. If the reference gives several valid alternatives, matching one is enough; if the reference lists several items that are all part of the answer (two signs together, a list of destinations), all of them are required. EXTRA information that the reference does not mention (more destinations, road numbers, distances, an exit number, more detail about the sign) is NOT an error as long as it does not contradict the reference: only content that contradicts the reference counts against the response. Likewise, MISSING secondary details of the reference (units such as "km/h", a distance such as "at 500 m", the side of a curve) are NOT an error if the main meaning is right ("Speed limit 50" for "Speed limit 50 km/h", "U-turn" for "a U-turn at 500 m", "curve ahead" for "curve to the right"), unless the response states something different (e.g. the opposite side). This does not apply to lists of destinations or several signs, where all the items are required. BUT if the reference itself says that several answers are valid ("both answers are correct", "all of them are correct", "any of them"), they are ALTERNATIVES: mentioning one of them correctly is enough. Only when the reference says that all of them must be answered ("both signs need to be answered") are all required.]
Score 1: A different sign or meaning, a wrong number, the opposite direction, or "not legible / not visible".
Score 2: Mostly wrong; the right category but the wrong content.
Score 3: Partially correct: only part of the required items, a bare number with no meaning, or the right sign plus a clearly wrong extra one.
Score 4: The same meaning, but imprecise.
Score 5: The same meaning/content as the reference (paraphrase or translation allowed).""",
}


def strip_reasoning(text: str) -> str:
    """Drop a reasoning judge's thinking so a '[RESULT]' drafted while thinking is not
    taken as the verdict: '<think>...</think>' blocks (also a bare '...</think>' when the
    chat template already opened <think> in the prompt, e.g. MiniMax/GLM), and gpt-oss's
    analysis channel (decoded as 'analysis...assistantfinal...'). An unclosed <think>
    yields ''."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        text = ""
    if "assistantfinal" in text:
        text = text.rsplit("assistantfinal", 1)[1]
    return text.strip()


def parse_result_fmt(text: str):
    """-> (score 1..5 or None, format_ok). Prometheus emits '... [RESULT] N'; a trailing
    '[N]' (CompassJudger's style) also counts as the expected format. Otherwise the
    last digit is used as a fallback and format_ok is False."""
    text = strip_reasoning(text)
    m = re.search(r"\[RESULT\]\s*([1-5])", text)
    if m:
        return int(m.group(1)), True
    m = re.search(r"\[\s*([1-5])\s*\]\s*$", text)
    if m:
        return int(m.group(1)), True
    m = re.search(r"([1-5])", text[::-1])  # last standalone digit as fallback
    return (int(m.group(1)) if m else None), False



def judge_prompt(task: str, question: str, gt: str, answer: str) -> str:
    if task not in TASK_RUBRICS:
        raise KeyError(f"no rubric for task '{task}'")
    return ABS_SYSTEM_PROMPT + "\n\n" + ABS_PROMPT.format(
        instruction=f"Answer this question about a driving video clip: {question}",
        response=answer, reference=gt, rubric=TASK_RUBRICS[task])


# ---- Scoring ----------------------------------------------------------------------------

def load_qa(path: Path) -> dict:
    """{clip stem: [(task, question, answer), ...]} of a GT / predictions JSONL."""
    out = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            out[Path(r["clip"]).stem] = [(qa.get("task_type", ""), qa["question"], str(qa["answer"]))
                                         for qa in r["answer"]["qa_pairs"]]
    return out


def build_rows(gt_path: Path, pred_path: Path) -> list[dict]:
    """One row per predicted QA, paired with the GT answer of the same clip and question
    (k-th occurrence of a question with the k-th one, in case a clip repeats a question)."""
    gt, pred = load_qa(gt_path), load_qa(pred_path)
    rows, missing = [], 0
    for clip, qas in pred.items():
        gt_by_q = collections.defaultdict(list)
        for task, q, a in gt.get(clip, []):
            gt_by_q[q].append((task, a))
        for _task, q, ans in qas:
            if not gt_by_q.get(q):
                missing += 1
                continue
            task, gt_ans = gt_by_q[q].pop(0)
            rows.append({"clip": clip, "task": task, "question": q, "gt": gt_ans, "answer": ans})
    if missing:
        print(f"WARNING: {missing} predicted QA without a GT answer (skipped)")
    return rows


def score(args):
    rows = build_rows(args.gt, args.pred)
    kept = []
    if args.only_missing:
        # re-judge only the rows of an existing scores file without a verdict (e.g. the judge ran
        # out of tokens); the scored rows are kept as they are
        old = [json.loads(l) for l in open(args.out)]
        kept = [r for r in old if r.get("judge") is not None]
        rows = [r for r in old if r.get("judge") is None]
    print(f"{len(rows)} QA to judge ({len(kept)} already scored)")
    from vllm import LLM, SamplingParams
    mem = {"gpu_memory_utilization": args.gpu_memory_utilization} if args.gpu_memory_utilization else {}
    llm = LLM(model=args.judge_model, dtype="bfloat16", max_model_len=MAX_MODEL_LEN,
              enforce_eager=True, trust_remote_code=True, **mem)
    sp = SamplingParams(max_tokens=args.max_new_tokens, temperature=0.0)
    outs = llm.chat([[{"role": "user", "content": judge_prompt(r["task"], r["question"], r["gt"], r["answer"])}]
                     for r in rows], sp)
    for r, o in zip(rows, outs):
        s, fmt = parse_result_fmt(o.outputs[0].text)
        if o.outputs[0].finish_reason == "length" and not fmt:
            s = None  # truncated mid-reasoning: no verdict
        r["judge"] = s
    rows = kept + rows
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_none = sum(r["judge"] is None for r in rows)
    print(f"-> {args.out} ({n_none} without a verdict; rerun with --only-missing and more --max-new-tokens)")


def summary(args):
    """Mean judge score (1-5) per task, clean and degraded side by side; ALL = every scored QA.
    Written to --out and printed."""
    cols = [(name, [json.loads(l) for l in open(f) if l.strip()])
            for name, f in (("clean", args.clean), ("degraded", args.degraded))]
    tasks = sorted({r["task"] for _, rows in cols for r in rows})
    mean = lambda xs: f"{statistics.mean(xs):.2f}" if xs else "-"
    lines = ["Mean judge score (1-5), gpt-oss-20b", "",
             f"{'task':<20}" + "".join(f"{name:>10}" for name, _ in cols),
             "-" * (20 + 10 * len(cols))]
    for t in tasks + ["ALL"]:
        if t == "ALL":
            lines.append("-" * (20 + 10 * len(cols)))
        lines.append(f"{t:<20}" + "".join(
            f"{mean([r['judge'] for r in rows if r['judge'] is not None and t in ('ALL', r['task'])]):>10}"
            for _, rows in cols))
    lines += ["", f"{'n QA':<20}" + "".join(f"{len(rows):>10}" for _, rows in cols),
              f"{'n without verdict':<20}" + "".join(f"{sum(r['judge'] is None for r in rows):>10}"
                                                    for _, rows in cols)]
    text = "\n".join(lines) + "\n"
    Path(args.out).write_text(text)
    print(text + f"-> {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="judge the predictions of one subset")
    s.add_argument("--gt", type=Path, required=True, help="GT JSONL of the subset")
    s.add_argument("--pred", type=Path, required=True, help="predictions JSONL of the same subset")
    s.add_argument("--out", type=Path, required=True, help="per-QA scores JSONL")
    s.add_argument("--judge-model", default=JUDGE_MODEL)
    s.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    s.add_argument("--gpu-memory-utilization", type=float, default=None,
                   help="fraction of the GPU memory vLLM reserves (default: vLLM's); lower it on a shared GPU")
    s.add_argument("--only-missing", action="store_true",
                   help="re-judge only the rows of --out without a verdict")
    m = sub.add_parser("summary", help="mean score per task, clean and degraded, to a text file")
    m.add_argument("--clean", type=Path, required=True, help="scores JSONL of the clean subset")
    m.add_argument("--degraded", type=Path, required=True, help="scores JSONL of the degraded subset")
    m.add_argument("--out", type=Path, default=Path("summary.txt"))
    args = ap.parse_args()
    {"score": score, "summary": summary}[args.cmd](args)


if __name__ == "__main__":
    main()
