import argparse
import json

import pandas as pd
import torch
from datasets import Dataset
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.prepare_data.output_generator import ModelGenerator
from src.utils.artifacts import artifact_writer
from src.utils.paths import csv_path, resource_path


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "config_path", help="YAML path relative to CONFIG_ROOT, or an absolute path"
    )
    args = parser.parse_args(argv)

    config = OmegaConf.load(resource_path("CONFIG_ROOT", "config") / args.config_path)
    data_root = resource_path("DATA_ROOT", "dataset")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_path = resource_path("MODEL_ROOT", "models") / config.model_name
    dataset_path = csv_path(data_root, config, "train")
    gen_output_path = (
        data_root / config.dataset_output_dir / f"{config.name}_generation.json"
    )
    if gen_output_path.exists():
        parser.error(f"Output already exists: {gen_output_path}")

    print(f"Loading model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True).to(
        device
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    print("Model loaded successfully.")

    print(f"Loading dataset from {dataset_path}...")
    df = pd.read_csv(dataset_path, nrows=config.nrow if "nrow" in config else None)

    if OmegaConf.select(config, "col_renames"):
        df = df.rename(columns=dict(OmegaConf.select(config, "col_renames")))

    dataset = Dataset.from_pandas(df)
    print("Dataset loaded successfully.")

    generator = ModelGenerator(tokenizer, model, config.generation)
    print("Generating summaries...")
    dataset = generator.generate_batch(dataset)
    print("Summaries generated successfully.")

    print(f"Saving generated summeries to {str(gen_output_path)}...")
    with artifact_writer(gen_output_path) as f:
        json.dump(dataset.to_dict(), f, ensure_ascii=False, indent=2)
    print("Saved successfully")


if __name__ == "__main__":
    main()
