# InternVL model code

Model code of [OpenGVLab/InternVL](https://github.com/OpenGVLab/InternVL) (`internvl_chat/internvl/model`
and `internvl_chat/internvl/conversation.py`, commit `2410d1dbf208f0e799459aff9376e5747dbf41a2`, MIT licence,
see `LICENSE`), unchanged. `vlms/infer.py` uses it to run InternVL3-2B with its own `model.chat`, which also
loads the fine-tuned checkpoints with their LoRA unmerged.
