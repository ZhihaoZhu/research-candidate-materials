import json
import random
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


def downsample_default_class(messages_list, completions, max_default=200):
    """
    Downsample 'default' playbook examples to reduce class imbalance.
    """
    default_indices = []
    other_indices = []
    for i, comp in enumerate(completions):
        playbook = re.search(r"<playbook>(.+?)</playbook>", comp["content"])
        if playbook and playbook.group(1) == "default":
            default_indices.append(i)
        else:
            other_indices.append(i)

    if len(default_indices) > max_default:
        random.seed(42)
        default_indices = random.sample(default_indices, max_default)

    keep_indices = sorted(other_indices + default_indices)
    return (
        [messages_list[i] for i in keep_indices],
        [completions[i] for i in keep_indices],
    )


def _shuffle_playbooks(user_content):
    """
    Shuffle the order of <Playbook> blocks within the <playbooks> section
    to prevent positional bias.
    """
    pb_start = user_content.find("<playbooks>")
    pb_end = user_content.find("</playbooks>")
    if pb_start < 0 or pb_end < 0:
        return user_content

    before = user_content[: pb_start + len("<playbooks>")]
    after = user_content[pb_end:]
    playbooks_section = user_content[pb_start + len("<playbooks>") : pb_end]

    # Split on <Playbook> tags, keeping the delimiter
    blocks = re.split(r"(<Playbook>)", playbooks_section)
    # Reconstruct individual playbook entries
    playbook_entries = []
    for i in range(1, len(blocks), 2):
        if i + 1 < len(blocks):
            playbook_entries.append(blocks[i] + blocks[i + 1])

    random.shuffle(playbook_entries)
    return before + "\n" + "".join(playbook_entries) + after


def convert_to_dataset(messages_list, completions, tokenizer, shuffle_playbooks=True):
    """
    Convert messages and completions to a dataset for training.
    """
    processed_messages = messages_list
    if shuffle_playbooks:
        processed_messages = []
        for messages in messages_list:
            shuffled = list(messages)  # shallow copy
            # Shuffle playbooks in the user message (index 1)
            shuffled[1] = {
                **shuffled[1],
                "content": _shuffle_playbooks(shuffled[1]["content"]),
            }
            processed_messages.append(shuffled)

    # Convert each message to templatized text
    prompts = [
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for messages in processed_messages
    ]

    full_texts = []
    for prompt, completion in zip(prompts, completions):
        full_texts.append(prompt + completion["content"])

    dataset = Dataset.from_dict({"text": full_texts})
    return dataset
