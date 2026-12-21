import argparse

import pandas as pd
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer import Trainer
from transformers.training_args import TrainingArguments

from src.utils.paths import resource_path

device = "cuda" if torch.cuda.is_available() else "cpu"


def process_one_data(data: dict, tokenizer: AutoTokenizer) -> dict:
    """Tokenize an article/summary pair without an additional prompt prefix.

    Args:
        data (dict): Example containing ``article`` and ``highlights`` fields.
        tokenizer (AutoTokenizer): Tokenizer used to format chat conversations.

    Returns:
        dict: Tokenized representation with labels masked for the prompt.
    """
    prompt = data["article"]
    response = data["highlights"]
    full_text = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ],
        tokenize=False,
    )

    tokenized = tokenizer(  # type: ignore
        full_text,
        truncation=True,
        padding="max_length",
        max_length=512,
    )

    prompt_only = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
    )
    prompt_len = len(
        tokenizer(prompt_only, truncation=True, max_length=512)["input_ids"]  # type: ignore
    )

    labels = tokenized["input_ids"].copy()
    labels[:prompt_len] = [-100] * prompt_len
    tokenized["labels"] = labels

    return tokenized


def preprocess_dataset(dataset: Dataset, tokenizer: AutoTokenizer) -> Dataset:
    """Apply ``process_one_data`` to each dataset example without prompts.

    Args:
        dataset (Dataset): Dataset containing article/summary pairs.
        tokenizer (AutoTokenizer): Tokenizer used for processing examples.

    Returns:
        Dataset: Tokenized dataset suitable for training.
    """
    return dataset.map(
        process_one_data,
        batched=False,
        remove_columns=dataset.column_names,
        desc="Processing dataset",
        fn_kwargs={"tokenizer": tokenizer},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir", help="New SFT output path relative to MODEL_ROOT"
    )
    args = parser.parse_args()
    model_root = resource_path("MODEL_ROOT", "models")
    data_root = resource_path("DATA_ROOT", "dataset")
    output_dir = (
        model_root / "finetuned-no-prompt" / "TinyLlama" / "TinyLlama-1.1B-Chat-v1.0"
    )
    if args.output_dir:
        output_dir = model_root / args.output_dir
    if output_dir.exists():
        parser.error(f"Choose a new --output-dir. This path exists: {output_dir}")

    # load model and tokenizer
    print("loading model")
    model_path = model_root / "sft" / "TinyLlama" / "TinyLlama-1.1B-Chat-v1.0"
    if not model_path.is_dir():
        model_path = model_root / "base" / "TinyLlama" / "TinyLlama-1.1B-Chat-v1.0"
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForCausalLM.from_pretrained(str(model_path)).to(device)
    model.warnings_issued = {}
    print("model loaded")

    print("loading dataet")
    dataset_path = data_root / ".kaggle" / "cnn_dailymail" / "train.csv"
    if not dataset_path.is_file():
        dataset_path = data_root / "cnn_dailymail" / "train.csv"
    df = pd.read_csv(dataset_path)  # Load subset of dataset
    dataset = Dataset.from_pandas(df)
    print("dataset loaded")

    print("preprocessing dataset")
    dataset = preprocess_dataset(dataset, tokenizer)
    print("dataset preprocessed")

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        num_train_epochs=3,
        logging_steps=50,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=5,
        fp16=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    print("starting training")
    trainer.train()
    print("training finished")
