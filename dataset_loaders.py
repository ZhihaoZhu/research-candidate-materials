import json
import re
from datasets import Dataset


def load_select_playbook_dataset(path):
    """
    Load the select playbook dataset from a JSONL file.
    """
    messages_list = []
    completions = []
    answers = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)

            messages_list.append(data["messages"])
            completions.append(data["completion"])

            playbook_match = re.search(r"<playbook>(.+?)</playbook>", data["completion"]["content"])
            if playbook_match:
                answers.append(playbook_match.group(1))
            else:
                answers.append(data["metadata"]["target_playbook"])

    return messages_list, answers, completions


def convert_to_dataset(messages_list, completions, tokenizer):
    """
    Convert messages and completions to a dataset for training.
    """
    # Convert each message to templatized text
    prompts = [
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for messages in messages_list
    ]

    full_texts = []
    for prompt, completion in zip(prompts, completions):
        full_texts.append(prompt + completion["content"])

    dataset = Dataset.from_dict({"text": full_texts})
    return dataset
