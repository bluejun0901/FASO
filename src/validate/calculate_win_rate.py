import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from omegaconf import OmegaConf
from openai import OpenAI
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.prepare_data.output_generator import (
    Generator,
    ModelGenerator,
    ReferenceSummaryGenerator,
)
from src.prepare_data.preference_scorers import get_preference_scorer
from src.utils.artifacts import artifact_writer
from src.utils.paths import csv_path, resource_path
from src.validate.win_rate_calculator import WinRateCalculator


def get_summary_generator(model_path: str, generation_config: OmegaConf) -> Generator:
    """Create a summary generator for the specified model path.

    Args:
        model_path (str): Path to a model directory or a reference keyword.
        generation_config (OmegaConf): Configuration governing generation behavior.

    Returns:
        Generator: Instance capable of producing summaries for evaluation.
    """
    model_path = model_path.strip()
    if model_path.lower().endswith("reference"):
        return ReferenceSummaryGenerator(generation_config)
    else:
        print(f"Loading model from {model_path}...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=True
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=True
        ).to(device)
        print("Model loaded successfully.")
        return ModelGenerator(tokenizer, model, generation_config)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "config_path", help="YAML path relative to CONFIG_ROOT, or an absolute path"
    )
    parser.add_argument(
        "target_path",
        type=str,
        help="relative path to target model or directory of models",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="optional relative path for outputs; defaults to config.result_dir",
    )
    args = parser.parse_args(argv)

    config = OmegaConf.load(resource_path("CONFIG_ROOT", "config") / args.config_path)
    model_root = resource_path("MODEL_ROOT", "models")
    data_root = resource_path("DATA_ROOT", "dataset")
    dataset_path = csv_path(data_root, config, "validation")

    print(f"Loading dataset from {dataset_path}...")
    df = pd.read_csv(dataset_path, nrows=config.validation.get("nrow"))
    df = df.rename(columns=dict(config.get("col_renames", {})))
    dataset = Dataset.from_pandas(df)
    print("Successfully loaded")

    ref_model_path = model_root / config.validation.ref_model_path
    models_path = model_root / args.target_path
    target_paths = sorted(
        path.parent
        for path in models_path.rglob("config.json")
        if path.parent != models_path
    )
    if not target_paths and (models_path / "config.json").is_file():
        target_paths = [models_path]
    if not target_paths:
        parser.error(f"No loadable model directory under {models_path}")
    target_paths = [path.relative_to(model_root) for path in target_paths]

    print("Target paths:")
    for p in target_paths:
        print(str(p))

    # Determine output directory
    result_dir = (
        Path(args.out_dir) if args.out_dir is not None else Path(config.result_dir)
    )
    out_path = data_root / result_dir
    out_path.mkdir(parents=True, exist_ok=True)

    print("Looking for existing results...")
    results: dict[str, list] = {}
    pending = []
    for target_model_path in target_paths:
        _, separator, step = target_model_path.name.partition("checkpoint-")
        is_checkpoint = bool(separator) and step.isdecimal()
        name = (
            target_model_path.parent.name if is_checkpoint else target_model_path.name
        )
        steps = int(step) if is_checkpoint else -1
        result_file = out_path / f"{name}_win_rate.json"
        if name not in results:
            results[name] = []
            if result_file.exists():
                with result_file.open(encoding="utf-8") as f:
                    existing_results = json.load(f)
                results[name] = (
                    existing_results
                    if isinstance(existing_results, list)
                    else [existing_results]
                )
        if steps not in {entry.get("step") for entry in results[name]}:
            pending.append((target_model_path, name, steps))
    print("Existing results loaded.")
    if not pending:
        print("All requested checkpoints already have results.")
        return

    client = OpenAI() if config.validation.scorer.type.lower() == "openai" else None
    win_rate_calculator = WinRateCalculator()
    win_rate_calculator.set_dataset(dataset)
    scorer = get_preference_scorer(config.validation.scorer, client)

    print(f"Processing reference model: {ref_model_path}")
    ref_output_name = config.validation.ref_model_path.replace("/", "_")
    if any(str(path).replace("/", "_") == ref_output_name for path in target_paths):
        ref_output_name = f"reference_{ref_output_name}"
    ref_output_out_filename = out_path / "outputs" / f"{ref_output_name}.json"
    if ref_output_out_filename.exists():
        win_rate_calculator.ref_responses = load_responses(ref_output_out_filename)
    else:
        ref_summary_generator = get_summary_generator(
            str(ref_model_path), config.validation.generation
        )
        win_rate_calculator.set_ref_generator(ref_summary_generator)
        win_rate_calculator.ref_generate()
        save_responses(ref_output_out_filename, win_rate_calculator.ref_responses)

    for j, (target_model_path, name, steps) in enumerate(pending, 1):
        print(f"Processing target model {j}/{len(pending)}: {target_model_path}")
        target_output_out_filename = (
            out_path / "outputs" / f"{str(target_model_path).replace('/', '_')}.json"
        )
        if target_output_out_filename.exists():
            win_rate_calculator.target_responses = load_responses(
                target_output_out_filename
            )
        else:
            target_summary_generator = get_summary_generator(
                str(model_root / target_model_path), config.validation.generation
            )
            win_rate_calculator.set_target_generator(target_summary_generator)
            win_rate_calculator.target_generate()
            save_responses(
                target_output_out_filename, win_rate_calculator.target_responses
            )

        print(f"Calculating win rate for {target_model_path}")
        win_rate, comp = win_rate_calculator.calculate_win_rate(dataset, scorer)
        print("Calculated successfully")

        result = {
            "ref_model": config.validation.ref_model_path,
            "target_model": name,
            "step": steps,
            "win_rate": win_rate,
            "n_compared": len([c for c in comp if c is not None]),
            "n_win": len([c for c in comp if c == 1]),
            "n_rows": len(comp),
            "comparisons": comp,
        }

        result_out_filename = out_path / f"{name}_win_rate.json"
        results[name].append(result)
        with artifact_writer(result_out_filename, replace=True) as f:
            json.dump(results[name], f, indent=2)


def load_responses(path: Path) -> Dataset:
    with path.open(encoding="utf-8") as handle:
        records = json.load(handle)
    return (
        Dataset.from_list(records)
        if isinstance(records, list)
        else Dataset.from_dict(records)
    )


def save_responses(path: Path, responses: Dataset | None) -> None:
    if responses is not None:
        with artifact_writer(path) as handle:
            json.dump(responses.to_list(), handle, indent=2)
        print(f"Responses saved to {path}")


if __name__ == "__main__":
    main()
