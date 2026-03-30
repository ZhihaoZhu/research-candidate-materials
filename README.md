# Select Playbook Training - Research Practical

## Overview

This project contains a workflow used to fine-tune a language model to perform playbook classification. Due to business constraints, we can only train on a subset of all traffic. As a result, the model does not perform well on the holdout test set, which is more representative of real-world traffic.

Over the course of this 120 minute practical, you should:
1. Investigate why the model does not generalize to the test set
2. Leverage various techniques to improve performance on the test dataset
3. Retrain the model and demonstrate improved test metrics
4. Suggest further improvements

There is no single "correct" way to improve model performance. You are strongly encouraged to **explore multiple approaches**.

## Classification Task

Here at Decagon, customers can define custom "playbooks" that contain logical steps that our AI agents can follow to better resolve their requests. Every time a user queries our AI agent, we want to figure out the best playbook to address the user's query.

We'd like to fine-tune a language model to select appropriate "playbooks" based on user queries, given the conversation so far and a description of the available playbooks.

### Data Format

Each datapoint in the `.jsonl` files is a JSON object with two keys: `messages`, `completion`.

**`messages`** is a list of two messages:

1. **System message** — instructs the model to act as a customer support agent for a specific company and includes the output format guidance.
2. **User message** — contains:
   - A `<conversation>` block with the multi-turn chat history (e.g. `[User] ...` / `[Agent] ...`)
   - A `<playbooks>` block listing all available playbooks for that customer, each with a name and description
   - Step-by-step instructions for evaluating playbook suitability

**`completion`** is the expected assistant response in this structured format:

```
<rationale>[A 1-3 sentence rationale for the playbook selection]</rationale>
<playbook>[The name of the selected playbook]</playbook>
```


## Project Structure

- **`train.py`** - Main training script using Modal for training on remote GPUs
- **`dataset_loaders.py`** - Functions to load and preprocess the training data
- **`utils.py`** - Utility functions for model loading, evaluation, and response generation
- **`initial_run_logs.txt`** - Training run logs from the initial training run
- **`select_playbook_train.jsonl`** - Training dataset
- **`select_playbook_valid.jsonl`** - Validation dataset
- **`select_playbook_test.jsonl`** - Holdout test dataset

## Setup & Requirements

### Python Environment

Create a virtual environment and install the required dependencies:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Modal Authentication

This project uses [Modal](https://modal.com/docs) to run training on remote GPUs. To authenticate:

```bash
modal token set --token-id ak-odkAMMVVVgOaNKjGWSpwfc --token-secret as-8ZSS1KJoIPHyHp9lsHgkR7 --profile=decagon-interview
modal profile activate decagon-interview
```

### OpenAI API

Feel free to leverage the OpenAI API with the provided API key.

## Run Fine-Tuning

To start a new fine-tuning job:

```bash
modal run --detach train.py
```

As currently implemented, each training run takes approximately **15-20 minutes**. Plan your time and approach accordingly.

### Monitoring Training Logs

Once a training run is launched with `--detach`, you can stream its logs using the [Modal CLI](https://modal.com/docs/reference/cli/app):

```bash
# stream logs by app ID (shown in the output of `modal run`)
modal app logs ap-XXXXXXXX
```

You can also list all running/recent apps with `modal app list`.

We do not currently support accessing logs through the Modal Web UI.

## Reference Materials

- **Modal documentation**: https://modal.com/docs
- **OpenAI API reference**: https://platform.openai.com/docs/api-reference/introduction

Good luck!


  <!-- 1. LoRA instead of full finetuning — preserve pre-trained generalization ability
  2. Cosine LR schedule + warmup + weight decay — better convergence and regularization
  3. Larger base model (Qwen3-4B with 4-bit) — better reading comprehension, fits easily on H100
  4. Downsample "default" class — 27% of train data, creates prediction bias
  5. Shuffle playbook order in options — prevent positional shortcuts
  6. Robust evaluation — case-insensitive matching, normalize whitespace
  7. Synthetic data via OpenAI API — generate diverse companies/playbooks to close the distribution gap
  8. Evaluate on full test set — 200 samples gives high variance -->