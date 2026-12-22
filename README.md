# Benchmarking Multimodal-Language Models for Autonomous Driving in Real-World Conditions

[![arXiv](https://img.shields.io/badge/arXiv-2612.34399-b31b1b.svg)](https://arxiv.org/abs/2612.34399)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-MEIGA-yellow)](https://huggingface.co/datasets/Cidaut/MEIGA)

Code of the MEIGA benchmark ([paper](https://arxiv.org/abs/2612.34399)). A vision-language model (VLM) answers the video
question-answering test set on the **clean** and on the **degraded** version of every clip
(`infer.sh`). An LLM judge then scores every answer against the ground truth (GT) (`eval.sh`).

<p align="center"><img src="assets/teaser_left.jpg" width="40.6%"> <img src="assets/teaser_mid.jpg" width="25.4%"> <img src="assets/teaser_right.jpg" width="32.4%"></p>

## 1. Installation

You need one NVIDIA GPU with 32 GB (e.g. an RTX 5090) and Python 3.12.

```bash
git clone <repo-url> MEIGA && cd MEIGA
python3 -m venv .venv
.venv/bin/pip install --no-deps -r requirements.txt
source .venv/bin/activate        # before running any script
```

## 2. Dataset

Download [MEIGA](https://huggingface.co/datasets/Cidaut/MEIGA) from Hugging Face into `data/MEIGA/`:

```bash
hf download Cidaut/MEIGA --repo-type dataset --local-dir data/MEIGA
```

It should look like this:

```
data/MEIGA/
├── test_videos.txt              # recordings of the test split
├── train_videos.txt             # recordings of the train split
├── diverse_clean.jsonl          # GT of the clean clips
├── diverse_degraded.jsonl       # GT of the degraded clips (same questions)
├── metadata/<ts>.json           # clip metadata (daytime, difficulty, GPS, EV, amplitude and delay)
└── clips/<ts>/
          ├── clean/<ts>_<i>.mp4       # clean clip
          ├── degraded/<ts>_<i>.mp4    # real degraded clip
          └── synthetic/<ts>_<i>.mp4   # the same clip, synthetically degraded
```

## 3. Models and weights

Base weights, and the judge [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b), are downloaded
from Hugging Face automatically. For gated models, accept the licence and run `hf auth login` first.
Fine-tuned weights go in `weights/<model>-ft/`.

| `MODEL` | Base weights | Fine-tuned weights |
|---|---|---|
| `internvl3-2b` | [OpenGVLab/InternVL3-2B](https://huggingface.co/OpenGVLab/InternVL3-2B) | [Cidaut/InternVL3-2b](https://huggingface.co/Cidaut/internvl3-2b-meiga-lora) |
| `qwen3.5-2b` | [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | [Cidaut/qwen3.5-2b](https://huggingface.co/Cidaut/qwen3.5-2b-meiga-lora) |
| `cosmos-reason2-2b` | [nvidia/Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B) | [Cidaut/cosmos-reason2-2b](https://huggingface.co/Cidaut/cosmos-reason2-2b-meiga-lora) |
| `gemma-4-e2b` | [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) | [Cidaut/Gemma4-e2b](https://huggingface.co/Cidaut/gemma-4-e2b-meiga-lora) |
| `qwen-drive-4b` | [Qwen/Qwen-Drive-1.0-4B](https://huggingface.co/Qwen/Qwen-Drive-1.0-4B) | [Cidaut/qwen-drive-1.0-4b](https://huggingface.co/Cidaut/qwen-drive-1.0-4b-meiga-lora) |
| `lfm3-vl-2b` | [LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B) | [Cidaut/lfm3-vl-2b](https://huggingface.co/Cidaut/lfm3-vl-2b-meiga-lora) |
| `ministral-3-3b` | [mistralai/Ministral-3-3B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) | [Cidaut/Ministral-3-3b](https://huggingface.co/Cidaut/ministral-3-3b-meiga-lora) |

## 4. Inference

```bash
# base model (zero-shot)
MODEL=qwen3.5-2b CLIPS_DIR=data/MEIGA bash infer.sh

# fine-tuned model
MODEL=qwen3.5-2b WEIGHTS=weights/qwen3.5-2b-ft FINETUNED=1 CLIPS_DIR=data/MEIGA bash infer.sh
```

The answers are written to `outputs/<MODEL>[_finetuned]_{clean,degraded}.jsonl`.

## 5. Evaluation

```bash
CLIPS_DIR=data/MEIGA PRED=outputs/qwen3.5-2b bash eval.sh
```

gpt-oss-20b scores every answer from 1 to 5 against the GT answer. The score is the **mean judge score** per task and overall, on clean and on degraded clips.

The output goes to `<PRED>_judge/`:

- `scores_{clean,degraded}.jsonl`: the score of every question.
- `summary.txt`: the mean score per task, clean and degraded side by side.



## Citation

```bibtex
@article{feijoo2026meiga,
  title   = {Benchmarking Multimodal-Language Models for Autonomous Driving in Real-World Conditions},
  author  = {Feijoo, Daniel and Garrido-Mellado, Paula and Sanchez, Marcelo and Garcia, Alvaro and Conde, Marcos V.},
  journal = {arXiv preprint arXiv:2612.34399},
  year    = {2026}
}
```

## Licence

- **Code.** Released under the [MIT License](LICENSE) (Copyright (c) 2026 Fundación CIDAUT), except `models/internvl`, which
  comes from [InternVL](https://github.com/OpenGVLab/InternVL) and keeps its own license (also MIT).
- **Dataset.** MEIGA is released under the
  [MEIGA Non-Commercial Research License](https://huggingface.co/datasets/Cidaut/MEIGA/blob/main/LICENSE.md), for
  non-commercial research only. Access is gated: accept the terms on the dataset page.
- **Fine-tuned weights.** The LoRA adapters are released under the MEIGA Models Non-Commercial Research License
  (`LICENSE.md` of each model repository in the [Cidaut](https://huggingface.co/Cidaut) organization). The base model keeps
  its own license, which still applies (see the `NOTICE.md` of each repository).

For commercial use, contact ikigai@cidaut.ai.

## Contact

If you have any questions, please contact danfei@cidaut.es and marcos.conde@cidaut.es

## Acknowledgements

This code builds on:

- [InternVL](https://github.com/OpenGVLab/InternVL): the model code of InternVL3-2B (`models/internvl`).
- [vLLM](https://github.com/vllm-project/vllm), [Transformers](https://github.com/huggingface/transformers)
  and [PEFT](https://github.com/huggingface/peft): inference of the VLMs and of the judge.
