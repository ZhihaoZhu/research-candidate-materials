import modal
import os
import shutil
import time

from dataset_loaders import load_select_playbook_dataset, convert_to_dataset
from utils import (
    load_models,
    run_accuracy_evaluation,
)


modal_app = modal.App("train_select_playbook")

# Create a volume to persist the trained model
model_volume = modal.Volume.from_name("select-playbook", create_if_missing=True)

training_image = (
    modal.Image.from_registry("pytorch/pytorch:2.7.0-cuda12.6-cudnn9-runtime")
    .apt_install("build-essential")
    .pip_install("unsloth", "vllm")
    .add_local_python_source("dataset_loaders", "utils")
)
gpu_config = "H100"


MODEL_NAME = "Qwen/Qwen3-0.6B"
MODEL_ARGS = {
    "max_seq_length": 8192,
    "load_in_8bit": False,
    "load_in_4bit": False,
    "full_finetuning": True,
}

RUN_TIMEOUT = 2 * 60 * 60  # 2 hours

NUM_ACCURACY_EVAL_SAMPLES = 200

def load_training_args():
    from trl import SFTConfig

    training_args = SFTConfig(
        learning_rate=1e-5,
        lr_scheduler_type="constant",
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=1,
        output_dir="outputs",
        eval_strategy="steps",
        eval_steps=50,
        logging_steps=10,
    )

    return training_args


@modal_app.function(
    image=training_image,
    gpu=gpu_config,
    timeout=RUN_TIMEOUT,
    volumes={"/models": model_volume},
)
def train(
    messages_list,
    completions,
    valid_messages_list,
    valid_completions,
    test_messages_list,
    test_completions,
):
    """
    Train a model on the select playbook dataset.
    """

    # Import unsloth first, then transformers for proper optimization
    from unsloth import FastLanguageModel
    from trl import SFTTrainer
    from transformers.models.auto.configuration_auto import AutoConfig
    import torch

    torch._dynamo.config.disable = True
    config = AutoConfig.from_pretrained(MODEL_NAME)

    model, tokenizer = load_models(
        MODEL_NAME,
        {"config": config, **MODEL_ARGS},
        for_inference=False,
    )

    train_dataset = convert_to_dataset(messages_list, completions, tokenizer)
    valid_dataset = convert_to_dataset(valid_messages_list, valid_completions, tokenizer)

    from trl import DataCollatorForCompletionOnlyLM

    response_template = "<|im_start|>assistant\n"
    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template,
        tokenizer=tokenizer,
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        args=load_training_args(),
        data_collator=collator,
    )
    model.eval()
    FastLanguageModel.for_inference(model)

    # Compute baseline classification accuracy
    baseline_train_accuracy = run_accuracy_evaluation(
        model=model,
        tokenizer=tokenizer,
        messages_list=messages_list,
        completions=completions,
        sample_size=NUM_ACCURACY_EVAL_SAMPLES,
    )
    baseline_valid_accuracy = run_accuracy_evaluation(
        model=model,
        tokenizer=tokenizer,
        messages_list=valid_messages_list,
        completions=valid_completions,
        sample_size=NUM_ACCURACY_EVAL_SAMPLES,
    )
    baseline_test_accuracy = run_accuracy_evaluation(
        model=model,
        tokenizer=tokenizer,
        messages_list=test_messages_list,
        completions=test_completions,
        sample_size=NUM_ACCURACY_EVAL_SAMPLES,
    )
    print(
        f"Baseline train accuracy: {baseline_train_accuracy:.2f}%, baseline valid accuracy: {baseline_valid_accuracy:.2f}%, baseline test accuracy: {baseline_test_accuracy:.2f}%"
    )

    trainer.train()

    # Save the final model locally
    local_model_dir = "outputs/final_model"
    trainer.save_model(local_model_dir)
    tokenizer.save_pretrained(local_model_dir)

    # Save model to the persistent volume
    timestamp = int(time.time())
    dest_dir = f"/models/select_playbook_model_v4_{timestamp}"
    if os.path.exists(dest_dir):
        shutil.rmtree(dest_dir)
    shutil.copytree(local_model_dir, dest_dir)

    # Final evaluation after training completes
    model.eval()
    FastLanguageModel.for_inference(model)

    final_train_accuracy = run_accuracy_evaluation(
        model=model,
        tokenizer=tokenizer,
        messages_list=messages_list,
        completions=completions,
        sample_size=NUM_ACCURACY_EVAL_SAMPLES,
    )
    final_valid_accuracy = run_accuracy_evaluation(
        model=model,
        tokenizer=tokenizer,
        messages_list=valid_messages_list,
        completions=valid_completions,
        sample_size=NUM_ACCURACY_EVAL_SAMPLES,
    )
    final_test_accuracy = run_accuracy_evaluation(
        model=model,
        tokenizer=tokenizer,
        messages_list=test_messages_list,
        completions=test_completions,
        sample_size=NUM_ACCURACY_EVAL_SAMPLES,
    )

    print(
        f"Final Results - Train Accuracy: {final_train_accuracy:.2f}%, Valid Accuracy: {final_valid_accuracy:.2f}%, Test Accuracy: {final_test_accuracy:.2f}%"
    )

    print(f"Model saved to volume at: {dest_dir}")


@modal_app.local_entrypoint()
def main():
    messages_list, _, completions = load_select_playbook_dataset(
        "select_playbook_train.jsonl"
    )
    valid_messages_list, _, valid_completions = load_select_playbook_dataset(
        "select_playbook_valid.jsonl"
    )
    test_messages_list, _, test_completions = load_select_playbook_dataset(
        "select_playbook_test.jsonl"
    )

    train.remote(
        messages_list,
        completions,
        valid_messages_list,
        valid_completions,
        test_messages_list,
        test_completions,
    )
