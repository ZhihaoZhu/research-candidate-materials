# Changes Made

## Code Changes

### `train.py`

- Switched from full fine-tuning to LoRA-style fine-tuning.
- Added `LORA_CONFIG` and applied `FastLanguageModel.get_peft_model(...)`.
- Increased learning rate, added cosine schedule, warmup, weight decay, checkpoint saving, and best-model loading.
- Increased evaluation sample size from `200` to `500`.

### `dataset_loaders.py`

- Added `downsample_default_class(...)` to reduce `default` label imbalance.
- Added `_shuffle_playbooks(...)` to randomize playbook ordering in prompts.
- Updated `convert_to_dataset(...)` to train on shuffled playbook orderings.

### `utils.py`

- Increased evaluation generation length from `150` to `250`.
- Made playbook-name matching more robust by normalizing whitespace/case and handling missing tags safely.
- Added a guarded fallback in `load_models(...)` for Qwen3/Unsloth compatibility.
- If model loading raises `TypeError` containing `max_position_embeddings`, the code now retries without `config` and `max_seq_length`.