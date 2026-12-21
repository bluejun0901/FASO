import argparse
import json

import torch
from datasets import Dataset
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.train.trainers import get_m_trainer
from src.utils.paths import resource_path


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "config_path", help="YAML path relative to CONFIG_ROOT, or an absolute path"
    )
    parser.add_argument(
        "dataset_path", help="Training JSON path relative to dataset_output_dir"
    )
    args = parser.parse_args(argv)

    config = OmegaConf.load(resource_path("CONFIG_ROOT", "config") / args.config_path)
    model_root = resource_path("MODEL_ROOT", "models")
    data_root = resource_path("DATA_ROOT", "dataset")
    log_root = resource_path("LOG_ROOT", "logs")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_path = model_root / config.model_name
    dataset_path = data_root / config.dataset_output_dir / args.dataset_path
    output_dir = model_root / config.model_output_dir / config.name
    log_dir = log_root / config.log_dir / config.name
    if output_dir.exists():
        parser.error(
            f"Run directory already exists: {output_dir}. Set a new name in the training YAML."
        )
    if log_dir.exists() and any(log_dir.iterdir()):
        parser.error(
            f"Log directory already contains results: {log_dir}. Set a new name in the training YAML."
        )

    print(f"Loading model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True).to(
        device
    )
    print("Model loaded successfully.")

    print(f"Loading training dataset from {dataset_path}...")
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    dataset = Dataset.from_dict(dataset)
    print("Loaded successfully")

    print("Creating trainer...")
    trainer = get_m_trainer(config.trainer, tokenizer, model)
    print("Trainer created")

    output_dir.mkdir(parents=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    print("Preprocessing data...")
    trainer.preprocess(dataset)
    print("Data preprocessed")

    print("Training...")
    trainer.train(str(output_dir), str(log_dir))
    print("Finished")


if __name__ == "__main__":
    main()
