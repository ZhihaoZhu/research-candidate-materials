def extract_from_xml(completion, tag):
    """
    Extract a specific tag from an XML-like string.
    """
    start_tag = "<" + tag + ">"
    end_tag = "</" + tag + ">"

    if start_tag not in completion or end_tag not in completion:
        return None

    start_idx = completion.find(start_tag) + len(start_tag)
    end_idx = completion.find(end_tag, start_idx)

    return completion[start_idx:end_idx].strip()


def generate_response_batch(model, tokenizer, messages_list, max_new_tokens=250):
    """
    Generate responses for multiple message lists using GPU batching with Unsloth optimizations.
    """
    import torch

    texts = [
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for messages in messages_list
    ]

    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
    ).to(model.device)

    input_lengths = []
    for text in texts:
        tokens = tokenizer.encode(text, add_special_tokens=True)
        input_lengths.append(len(tokens))

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            temperature=1.0,
            use_cache=True,
        )

    # Decode each output, skipping the input portion
    responses = []
    response_tokens = []

    for i, (output, input_length) in enumerate(zip(outputs, input_lengths)):
        # Extract only the generated tokens (skip input)
        output_tokens = output[input_length:]
        response = tokenizer.decode(output_tokens, skip_special_tokens=True)

        responses.append(response)
        response_tokens.append(output_tokens)

    return responses, response_tokens


def run_accuracy_evaluation(
    model, tokenizer, messages_list, completions, sample_size=100, batch_size=16
):
    """
    Run evaluation and return metrics using optimized batched generation with Unsloth.
    """

    # Run validation on a subset for speed
    subset_size = min(sample_size, len(messages_list))
    subset_messages = messages_list[:subset_size]
    subset_answers = completions[:subset_size]

    correct = 0
    total = 0

    # Use optimized batched generation - process in smaller chunks for memory efficiency
    for i in range(0, len(subset_messages), batch_size):
        batch_messages = subset_messages[i : i + batch_size]
        batch_answers = subset_answers[i : i + batch_size]

        responses, _ = generate_response_batch(
            model,
            tokenizer,
            batch_messages,
        )

        for response, completion in zip(responses, batch_answers):
            selected_playbook = extract_from_xml(response, "playbook")
            ground_truth_playbook = extract_from_xml(completion["content"], "playbook")

            total += 1
            if (
                selected_playbook is not None
                and ground_truth_playbook is not None
                and selected_playbook.strip().lower() == ground_truth_playbook.strip().lower()
            ):
                correct += 1

    accuracy = (correct / total) * 100 if total > 0 else 0

    return accuracy


def load_models(
    model_name,
    model_args,
    for_inference=True,
):
    """
    Load a model and tokenizer from a pretrained checkpoint.
    """
    from unsloth import FastLanguageModel

    load_kwargs = dict(model_args)

    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            **load_kwargs,
        )
    except TypeError as exc:
        if "max_position_embeddings" not in str(exc):
            raise

        # Some Qwen3 / Unsloth combinations reject the sequence-length override
        # during model construction. Fall back to the model default context size.
        load_kwargs.pop("config", None)
        load_kwargs.pop("max_seq_length", None)
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            **load_kwargs,
        )

    if for_inference:
        FastLanguageModel.for_inference(model)

    return model, tokenizer


def create_openai_client():
    """
    Create and return an OpenAI client using API key from .env file.
    """

    import os
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY not found in environment variables. "
            "Please make sure it's set in your .env file."
        )

    # Create and return OpenAI client
    client = OpenAI(api_key=api_key)

    return client
