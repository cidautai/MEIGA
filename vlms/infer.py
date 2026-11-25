#!/usr/bin/env python3
"""
Inference of InternVL3-2B and the small VLMs on the TEST split, base or fine-tuned, with the protocol
of the paper (the same for every model, so all results are comparable):
  - test split = recordings of <clips>/test_videos.txt, clean AND degraded version of every clip;
  - 30 frames at the centre of 30 equal segments, each resized to 448x448;
  - first turn = 'This driving clip lasts X seconds.' + 'Frame at T.TTs: <image>' per frame
    [+ 'The video may be DEGRADED (blur, noise, compression).' for BASE models on degraded clips]
    + the first question; the other questions are asked one per turn in the SAME chat (the model's
    own answers stay in the history); free text, greedy decoding, thinking switched off, 1024 new tokens.
Questions = the dataset GT of each subset (<clips>/diverse_<subset>.jsonl).

Output, one JSONL per subset in the GT format, ready for eval.sh:
  <out-dir>/<name>_<subset>.jsonl
  {"clip": "<ts>_<i>.mp4", "answer": {"qa_pairs": [{"task_type", "question", "answer"}, ...]}}

  python vlms/infer.py MODEL --clips <dataset> --out-dir outputs [--weights <dir>] [--finetuned]

--weights: the model's weights (default: the base model), a full checkpoint or the released fine-tuned
weights (LoRA of the LLM and the vision encoder + the projector), which are put together with the base
model as in the paper: a PEFT adapter (adapter_config.json) is applied unmerged by the transformers models
and merged once into <weights>/merged/ for the vLLM models; InternVL3-2B (lora.safetensors, run with its
own code, model.chat) is rebuilt once into <weights>/full/ with its LoRA unmerged.
--finetuned: a fine-tuned model (no degradation warning).
Several GPUs: one process per GPU with --shard I/N, then --merge (see infer.sh).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
DEG_WARNING = "The video may be DEGRADED (blur, noise, compression).\n"

# MODEL -> base weights (HF id), backend and loading options
#   internvl: InternVL's own code and model.chat; vllm / hf: chat templates of vLLM / transformers
MODELS = {
    "internvl3-2b": dict(path="OpenGVLab/InternVL3-2B", backend="internvl"),
    "qwen3.5-2b": dict(path="Qwen/Qwen3.5-2B", backend="vllm"),
    "cosmos-reason2-2b": dict(path="nvidia/Cosmos-Reason2-2B", backend="vllm"),
    "gemma-4-e2b": dict(path="google/gemma-4-E2B-it", backend="vllm"),
    # the inner Qwen3.5 VLM of Qwen-Drive-1.0-4B, extracted on first use (qwen_drive_vlm)
    "qwen-drive-4b": dict(path=str(REPO / "weights" / "qwen-drive-4b"), backend="vllm",
                          extract_from="Qwen/Qwen-Drive-1.0-4B"),
    # vLLM has no support for these two: plain transformers
    "lfm3-vl-2b": dict(path="LiquidAI/LFM3-VL-2B", backend="hf", batch_size=8, hf_batch_size=8),
    "ministral-3-3b": dict(path="mistralai/Ministral-3-3B-Instruct-2512", backend="hf", batch_size=1,
                           hf_batch_size=1, fp8_dequantize=True, proc_kwargs=dict(fix_mistral_regex=True)),
}


# ---------------------------------------------------------------------------
# Test items and frames
# ---------------------------------------------------------------------------

def get_index(num_segments, max_frame, first_idx=0):
    """Frame indices at the centre of num_segments equal segments (InternVL)."""
    seg = float(max_frame - first_idx) / num_segments
    return np.array([int(first_idx + seg / 2 + np.round(seg * i)) for i in range(num_segments)])


def strip_thinking(answer: str) -> str:
    """Text after a <think>...</think> block ("" if the block was never closed)."""
    if "<think>" in answer:
        if "</think>" in answer:
            return answer.split("</think>", 1)[1].strip()
        return ""
    if "</think>" in answer:
        return answer.rsplit("</think>", 1)[1].strip()
    return answer


def load_gt(path):
    """{<stem>.mp4: qa_pairs} of a GT JSONL."""
    gt = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            if isinstance(r.get("answer"), dict) and r["answer"].get("qa_pairs"):
                gt[r["clip"]] = r["answer"]["qa_pairs"]
    return gt


def load_items(a):
    """Test clip-subsets in a fixed order (test <ts> sorted, clips sorted, subsets); each item carries
    the questions of ITS subset's GT."""
    clips = Path(a.clips)
    test_ts = sorted(l.strip() for l in open(clips / "test_videos.txt") if l.strip())
    gt = {s: load_gt(clips / f"diverse_{s}.jsonl") for s in a.subsets}
    items = []
    for ts in test_ts:
        clean = clips / "clips" / ts / "clean"
        if not clean.is_dir():
            continue
        for video in sorted(clean.glob("*.mp4")):
            for sub in a.subsets:
                v, qa = clips / "clips" / ts / sub / video.name, gt[sub].get(video.name)
                if qa is not None and v.exists():
                    items.append(dict(clip=video.name, subset=sub, video=v, qa=qa))
    return items


def load_frames(path, n, size):
    """n frames at segment centres, resized to size x size (bicubic), their timestamps and the duration."""
    from decord import VideoReader, cpu
    vr = VideoReader(str(path), ctx=cpu(0), num_threads=1)
    fps = float(vr.get_avg_fps())
    idx = get_index(n, len(vr) - 1)
    imgs = [Image.fromarray(vr[int(i)].asnumpy()).convert("RGB").resize((size, size), Image.BICUBIC)
            for i in idx]
    return imgs, [round(int(i) / fps, 2) for i in idx], len(vr) / fps


# ---------------------------------------------------------------------------
# InternVL3: its own code, model.chat (the procedure of the InternVL3 paper results)
# ---------------------------------------------------------------------------

class InternVLBackend:
    """InternVL's model.chat: one 448x448 tile per frame (ImageNet normalisation), the real-seconds
    prefix 'This driving clip lasts X seconds.\\nFrame at T.TTs: <image>\\n...', one question per
    turn with the history, greedy."""

    def __init__(self, a, cfg):
        import torch
        import torchvision.transforms as T
        from torchvision.transforms.functional import InterpolationMode
        from transformers import AutoTokenizer
        sys.path.insert(0, str(REPO / "models"))
        from internvl.model.internvl_chat import InternVLChatConfig, InternVLChatModel
        self.torch = torch
        config = InternVLChatConfig.from_pretrained(cfg["path"])
        try:
            import flash_attn  # noqa: F401
        except ImportError:
            # InternVL's code falls back to eager attention without flash_attn, but recent transformers
            # read the "flash_attention_2" saved in the LLM config instead: make the fallback explicit
            config.llm_config._attn_implementation = "eager"
        self.model = InternVLChatModel.from_pretrained(cfg["path"], config=config, torch_dtype=torch.bfloat16,
                                                       low_cpu_mem_usage=True).eval().cuda()
        self.tok = AutoTokenizer.from_pretrained(cfg["path"], trust_remote_code=True, use_fast=False)
        self.transform = T.Compose([
            T.Resize((a.size, a.size), interpolation=InterpolationMode.BICUBIC), T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])
        self.gen = dict(max_new_tokens=a.max_new_tokens, do_sample=False)

    def answer(self, it, frames, warning):
        imgs, times, duration = frames
        pv = self.torch.stack([self.transform(im) for im in imgs]).to(self.torch.bfloat16).cuda()
        prefix = f"This driving clip lasts {duration:.2f} seconds.\n"
        prefix += "".join(f"Frame at {t:.2f}s: <image>\n" for t in times) + warning
        hist, ans = None, []
        with self.torch.no_grad():
            for k, qa in enumerate(it["qa"]):
                q = (prefix + qa["question"]) if k == 0 else qa["question"]
                r, hist = self.model.chat(self.tok, pv, q, self.gen, num_patches_list=[1] * len(imgs),
                                          history=hist, return_history=True)
                ans.append(r.strip())
        return ans


# ---------------------------------------------------------------------------
# Other small VLMs: chat templates of vLLM / transformers
# ---------------------------------------------------------------------------

def first_turn(imgs, times, duration, question, warning):
    """'This driving clip lasts X seconds.\\n' + 'Frame at T.TTs: <image>\\n' per frame + [warning] +
    question, as chat content parts (the newlines go inside the text parts: Mistral's template would
    join standalone "\\n" parts with \\n\\n)."""
    c, head = [], f"This driving clip lasts {duration:.2f} seconds.\n"
    for t, im in zip(times, imgs):
        c += [{"type": "text", "text": head + f"Frame at {t:.2f}s: "}, {"type": "image", "image": im}]
        head = "\n"
    return c + [{"type": "text", "text": "\n" + warning + question}]


class VllmBackend:
    def __init__(self, a, cfg):
        from vllm import LLM, SamplingParams
        self.llm = LLM(model=cfg["path"], dtype="auto", trust_remote_code=True,
                       gpu_memory_utilization=a.gpu_memory_utilization, max_model_len=a.max_model_len,
                       limit_mm_per_prompt={"image": a.frames}, max_num_seqs=a.max_num_seqs,
                       tensor_parallel_size=1)
        self.sp = SamplingParams(max_tokens=a.max_new_tokens, temperature=0.0)

    @staticmethod
    def _msg(m):
        if isinstance(m["content"], str):
            return m
        return {**m, "content": [{"type": "image_pil", "image_pil": p["image"]} if p["type"] == "image"
                                 else p for p in m["content"]]}

    def chat(self, convs):
        outs = self.llm.chat([[self._msg(m) for m in c] for c in convs], self.sp, use_tqdm=False,
                             chat_template_kwargs={"enable_thinking": False})
        return [o.outputs[0].text for o in outs]


class HfBackend:
    """Plain transformers generation (greedy, no repetition penalty), left-padded batches; a LoRA adapter
    is applied unmerged on the base model."""

    def __init__(self, a, cfg):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(cfg["path"], trust_remote_code=True,
                                                  **cfg.get("proc_kwargs", {}))
        kw = {}
        if cfg.get("fp8_dequantize"):
            from transformers import FineGrainedFP8Config
            kw["quantization_config"] = FineGrainedFP8Config(dequantize=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            cfg["path"], dtype=torch.bfloat16, trust_remote_code=True, **kw)
        if cfg.get("adapter"):
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, cfg["adapter"])
        self.model = self.model.cuda().eval()
        self.mnt, self.bs = a.max_new_tokens, a.hf_batch_size

    def chat(self, convs):
        out = []
        tok = self.proc.tokenizer
        side, tok.padding_side = tok.padding_side, "left"  # batched generation: pad left
        for i in range(0, len(convs), self.bs):
            inp = self.proc.apply_chat_template(
                convs[i:i + self.bs], add_generation_prompt=True, tokenize=True, return_dict=True,
                return_tensors="pt", padding=True, enable_thinking=False).to(self.model.device)
            with self.torch.no_grad():
                gen = self.model.generate(**inp, max_new_tokens=self.mnt, do_sample=False,
                                          temperature=None, top_k=None, top_p=None, repetition_penalty=1.0)
            out += self.proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        tok.padding_side = side
        return out


def answer_chat(states, chat):
    """Questions of a batch of clip-subsets, one per turn in the same chat, the clips batched turn by turn."""
    for k in range(max((len(s["it"]["qa"]) for s in states), default=0)):
        act = [s for s in states if k < len(s["it"]["qa"])]
        for s in act:
            q = s["it"]["qa"][k]["question"]
            s["conv"].append({"role": "user", "content": first_turn(*s["frames"], q, s["warn"]) if k == 0 else q})
        for s, text in zip(act, chat([s["conv"] for s in act])):
            ans = strip_thinking(text).strip()
            s["ans"].append(ans)
            s["conv"].append({"role": "assistant", "content": ans})


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def out_file(a, sub, shard=None):
    return a.out_dir / (f"{a.name}_{sub}" + (f".part{shard}" if shard is not None else "") + ".jsonl")


def merge(a):
    """Join the .part<I> files of every subset into <name>_<subset>.jsonl (test order)."""
    order = {(it["subset"], it["clip"]): i for i, it in enumerate(load_items(a))}
    for sub in a.subsets:
        parts = sorted(a.out_dir.glob(f"{a.name}_{sub}.part*.jsonl"))
        if not parts:  # a single process writes <name>_<subset>.jsonl directly
            continue
        recs = [json.loads(l) for p in parts for l in open(p) if l.strip()]
        recs.sort(key=lambda r: order[(sub, r["clip"])])
        with open(out_file(a, sub), "w") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for p in parts:
            p.unlink()
        n_test = sum(1 for s, _c in order if s == sub)
        print(f"{sub}: {len(recs)} / {n_test} test clips -> {out_file(a, sub)}")


QWEN_DRIVE_FILES = ["config.json", "model.safetensors", "chat_template.jinja", "generation_config.json",
                    "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "merges.txt",
                    "vocab.json"]
# generic transformers defaults that vlm_config carries and a Qwen3.5 config.json does not
QWEN_DRIVE_DEFAULT_KEYS = {"id2label", "label2id", "problem_type", "output_attentions", "output_hidden_states",
                           "return_dict", "is_encoder_decoder", "chunk_size_feed_forward", "_name_or_path"}
QWEN_VIDEO_PREPROCESSOR = {
    "size": {"longest_edge": 25165824, "shortest_edge": 4096}, "patch_size": 16, "temporal_patch_size": 2,
    "merge_size": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
    "processor_class": "Qwen3VLProcessor", "video_processor_type": "Qwen3VLVideoProcessor"}


def qwen_drive_vlm(src, out):
    """Write the inner VLM of Qwen-Drive-1.0-4B (QwenDriveForPlanning, which vLLM cannot load) as a plain
    Qwen3.5 checkpoint: its 'vlm.*' weights without the prefix and its 'vlm_config' as config.json. The
    weights are not changed. src: HF id or local dir of Qwen-Drive-1.0-4B. Done once (file lock: one
    process per GPU may get here at the same time)."""
    import fcntl
    import shutil
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.parent / f".{out.name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (out / "config.json").exists():
            return
        if not Path(src).is_dir():
            from huggingface_hub import snapshot_download
            print(f"downloading {src} ...")
            src = snapshot_download(src, allow_patterns=QWEN_DRIVE_FILES)
        src = Path(src)
        from safetensors import safe_open
        from safetensors.torch import save_file
        print(f"extracting the VLM of {src} -> {out}")
        tmp = out.with_name(out.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        with safe_open(src / "model.safetensors", framework="pt") as f:
            weights = {k.removeprefix("vlm."): f.get_tensor(k) for k in f.keys() if k.startswith("vlm.")}
        save_file(weights, tmp / "model.safetensors", metadata={"format": "pt"})
        del weights
        root = json.load(open(src / "config.json"))
        conf = {k: v for k, v in root["vlm_config"].items() if k not in QWEN_DRIVE_DEFAULT_KEYS}
        conf["transformers_version"] = root["transformers_version"]
        json.dump(conf, open(tmp / "config.json", "w"), indent=2)
        json.dump(QWEN_VIDEO_PREPROCESSOR, open(tmp / "video_preprocessor_config.json", "w"), indent=4)
        for name in QWEN_DRIVE_FILES:
            if name not in ("config.json", "model.safetensors"):
                shutil.copy(src / name, tmp / name)
        tmp.rename(out)


def merge_lora(base, adapter, out):
    """Merge a LoRA adapter (+ the projector it trains in full) into its base model and save it as a
    standalone checkpoint that vLLM can load, as for the paper (bf16). Done once (file lock)."""
    import fcntl
    import shutil
    out = Path(out)
    with open(out.parent / f".{out.name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (out / "config.json").exists():
            return
        import torch
        from peft import PeftModel
        from safetensors import safe_open
        from safetensors.torch import save_file
        from transformers import AutoModelForImageTextToText, AutoProcessor
        print(f"merging the LoRA adapter {adapter} into {base} -> {out}")
        tmp = out.with_name(out.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, trust_remote_code=True)
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload().to(torch.bfloat16)
        model.save_pretrained(tmp, safe_serialization=True)
        AutoProcessor.from_pretrained(base, trust_remote_code=True).save_pretrained(tmp)
        del model
        # tensors of the base checkpoint that the transformers class does not keep (e.g. Gemma 4's k_norm of
        # its KV-shared layers) are dropped by save_pretrained, but vLLM wants them: copy them unchanged
        if not Path(base).is_dir():
            from huggingface_hub import snapshot_download
            base = snapshot_download(base, allow_patterns=["*.safetensors"])
        have = set()
        for f in tmp.glob("model*.safetensors"):
            with safe_open(f, "pt") as g:
                have |= set(g.keys())
        extra = {}
        for f in sorted(Path(base).glob("model*.safetensors")):
            with safe_open(f, "pt") as g:
                extra.update({k: g.get_tensor(k) for k in g.keys() if k not in have})
        if extra:
            save_file(extra, tmp / "extra.safetensors", metadata={"format": "pt"})
        tmp.rename(out)


def internvl_full(base, weights, out):
    """Rebuild the full fine-tuned InternVL checkpoint (LoRA unmerged, as InternVL's code saves and
    loads it) from its released part, <weights>/lora.safetensors (the LoRA of the LLM and of the
    vision encoder + the MLP projector, trained in full), and the frozen weights of the base model,
    renamed into the LoRA-wrapped modules. Done once (file lock)."""
    import fcntl
    import shutil
    out, weights = Path(out), Path(weights)
    with open(out.parent / f".{out.name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (out / "config.json").exists():
            return
        from safetensors import safe_open
        from safetensors.torch import save_file
        if not Path(base).is_dir():
            from huggingface_hub import snapshot_download
            base = snapshot_download(base, allow_patterns=["model.safetensors"])
        print(f"rebuilding the fine-tuned InternVL from {weights} + {base} -> {out}")
        tmp = out.with_name(out.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        with safe_open(weights / "lora.safetensors", "pt") as f:
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        lora_mods = {k.split(".lora_")[0] for k in tensors if ".lora_" in k}

        def wrapped(k):  # name of a base tensor in the LoRA-wrapped model
            for top in ("language_model.", "vision_model."):
                if k.startswith(top):
                    k = top + "base_model.model." + k[len(top):]
                    mod, leaf = k.rsplit(".", 1)
                    return f"{mod}.base_layer.{leaf}" if mod in lora_mods else k
            return k

        with safe_open(Path(base) / "model.safetensors", "pt") as f:
            for k in f.keys():
                tensors.setdefault(wrapped(k), f.get_tensor(k))  # the trained projector is kept
        save_file(tensors, tmp / "model.safetensors", metadata={"format": "pt"})
        for p in weights.iterdir():
            if p.is_file() and p.suffix != ".safetensors":
                shutil.copy(p, tmp / p.name)
        tmp.rename(out)


def model_config(a):
    """Preset of MODEL with --weights: the model's own checkpoint, or a LoRA adapter dir
    (adapter_config.json). A LoRA adapter is applied unmerged on the base weights by the transformers
    models, and merged once into <weights>/merged/ for the vLLM models."""
    cfg = dict(MODELS[a.model])
    if a.base_weights:
        cfg["path"] = a.base_weights

    def base():  # the base weights, extracted first for Qwen-Drive
        if "extract_from" in cfg and cfg["path"] == MODELS[a.model]["path"]:
            qwen_drive_vlm(cfg["extract_from"], cfg["path"])
        return cfg["path"]

    if not a.weights:
        base()
    elif cfg["backend"] == "internvl" and (Path(a.weights) / "lora.safetensors").exists():
        full = Path(a.weights) / "full"
        if not (full / "config.json").exists():
            internvl_full(base(), a.weights, full)
        cfg["path"] = str(full)
    elif cfg["backend"] != "internvl" and (Path(a.weights) / "adapter_config.json").exists():
        if cfg["backend"] == "vllm":
            merged = Path(a.weights) / "merged"
            if not (merged / "config.json").exists():
                merge_lora(base(), a.weights, merged)
            cfg["path"] = str(merged)
        else:
            cfg["path"], cfg["adapter"] = base(), a.weights
    else:
        cfg["path"] = a.weights
        conf = Path(a.weights) / "config.json"
        if conf.exists() and "quantization_config" not in json.load(open(conf)):
            cfg.pop("fp8_dequantize", None)  # a bf16 checkpoint (e.g. a merged fine-tuned model)
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=list(MODELS))
    ap.add_argument("--clips", type=Path, required=True, help="dataset directory")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--name", default=None, help="output files <name>_<subset>.jsonl (default: MODEL)")
    ap.add_argument("--weights", default=None, help="model weights or LoRA adapter dir (default: the base model)")
    ap.add_argument("--base-weights", default=None, help="local dir of the base model (default: its HF id)")
    ap.add_argument("--finetuned", action="store_true", help="fine-tuned model: no degradation warning")
    ap.add_argument("--subsets", nargs="+", default=["clean", "degraded"], choices=["clean", "degraded"])
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--max-new-tokens", type=int, default=1024, help="per answer")
    ap.add_argument("--batch-size", type=int, default=None, help="clips per batch (default: per model, 16)")
    ap.add_argument("--hf-batch-size", type=int, default=None,
                    help="transformers: conversations per generate (default: per model, 4)")
    ap.add_argument("--limit", type=int, default=0, help="quick tests: only the first N clip-subsets")
    ap.add_argument("--shard", default=None, metavar="I/N",
                    help="answer every N-th clip-subset starting at I (one process per GPU); then --merge")
    ap.add_argument("--merge", action="store_true", help="join the .part<I> files and exit")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--max-num-seqs", type=int, default=64,
                    help="vLLM cap on concurrent sequences (hybrid Mamba models need it low enough)")
    a = ap.parse_args()
    a.name = a.name or a.model
    if a.merge:
        return merge(a)

    cfg = model_config(a)
    a.batch_size = a.batch_size or cfg.get("batch_size", 16)
    a.hf_batch_size = a.hf_batch_size or cfg.get("hf_batch_size", 4)
    items = load_items(a)
    shard = None
    if a.shard:
        shard, n_shards = map(int, a.shard.split("/"))
        assert 0 <= shard < n_shards, a.shard
        items = items[shard::n_shards]
    if a.limit:
        items = items[:a.limit]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    done = set()  # resume: clip-subsets already answered
    for sub in a.subsets:
        p = out_file(a, sub, shard)
        if p.exists():
            done |= {(sub, json.loads(l)["clip"]) for l in open(p) if l.strip()}
    todo = [it for it in items if (it["subset"], it["clip"]) not in done]
    print(f"{a.name}: {len(todo)} clip-subsets to answer ({len(done)} done) | {cfg['backend']} {cfg['path']}"
          f"{' + adapter ' + cfg['adapter'] if 'adapter' in cfg else ''} | "
          f"{'fine-tuned' if a.finetuned else 'base: warning on degraded'}")
    if not todo:
        return

    t0 = time.time()
    backend = {"internvl": InternVLBackend, "vllm": VllmBackend, "hf": HfBackend}[cfg["backend"]](a, cfg)
    t1 = time.time()
    print(f"model loaded in {t1 - t0:.0f} s")
    for start in range(0, len(todo), a.batch_size):
        states = []
        for it in todo[start:start + a.batch_size]:
            try:
                frames = load_frames(it["video"], a.frames, a.size)
            except Exception as e:
                print(f"{it['clip']} [{it['subset']}] ERROR loading ({type(e).__name__}: {e}); skip")
                continue
            warn = DEG_WARNING if it["subset"] == "degraded" and not a.finetuned else ""
            states.append(dict(it=it, frames=frames, warn=warn, conv=[], ans=[]))
        if cfg["backend"] == "internvl":
            for s in states:
                s["ans"] = backend.answer(s["it"], s["frames"], s["warn"])
        else:
            answer_chat(states, backend.chat)
        for s in states:
            rec = {"clip": s["it"]["clip"], "answer": {"qa_pairs": [
                {"task_type": qa.get("task_type", ""), "question": qa["question"], "answer": ans}
                for qa, ans in zip(s["it"]["qa"], s["ans"])]}}
            with open(out_file(a, s["it"]["subset"], shard), "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n = min(start + a.batch_size, len(todo))
        el = time.time() - t1
        print(f"{n}/{len(todo)} | {el:.0f} s ({n / el:.2f} clip-subsets/s, ETA {(len(todo) - n) / (n / el) / 60:.0f} min)",
              flush=True)


if __name__ == "__main__":
    sys.exit(main())
