import argparse
import json

from datasets import Dataset
from omegaconf import OmegaConf
from openai import OpenAI

from src.prepare_data.preference_scorers import (
    PreferenceScorer,
    get_preference_scorer,
    is_preference_two_step,
)
from src.utils.artifacts import artifact_writer
from src.utils.paths import resource_path
from src.utils.utility import get_filename


def generate_comparisons(dataset: Dataset, scorer: PreferenceScorer) -> list[dict]:
    """Generate comparison pairs from a dataset for preference scoring.

    Args:
        dataset (Dataset): Dataset containing prompts, references, and generations.
        scorer (PreferenceScorer): Scorer used to determine if references are needed.

    Returns:
        list[dict]: List of comparison dictionaries with prompts and responses.
    """
    pairs = []
    for k, example in enumerate(dataset):
        prompt = example["prompt"]  # type: ignore
        ref = example["reference"] if scorer.require_ref() else ""  # type: ignore
        generated = example["generated"]  # type: ignore

        for i, y1 in enumerate(generated):
            for j, y2 in enumerate(generated):
                if i < j:
                    pairs.append(
                        {
                            "prompt": prompt,
                            "y1": y1,
                            "y2": y2,
                            "ref": ref,
                            "id": f"{k}, {i}, {j}",
                        }
                    )

    return pairs


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "config_path", help="YAML path relative to CONFIG_ROOT, or an absolute path"
    )
    parser.add_argument(
        "gen_filename", help="Generation JSON path relative to dataset_output_dir"
    )
    parser.add_argument(
        "--cached",
        "-o",
        help="Resume a JSONL file relative to dataset_output_dir",
    )
    args = parser.parse_args(argv)

    config = OmegaConf.load(resource_path("CONFIG_ROOT", "config") / args.config_path)
    data_dir = resource_path("DATA_ROOT", "dataset") / config.dataset_output_dir
    resume = args.cached not in (None, "None")
    filename = f"{config.name}_comparison_{config.scorer.type}.jsonl"
    output_path = data_dir / (args.cached if resume else filename)
    if not resume and output_path.exists():
        parser.error(f"Output already exists: {output_path}. Use --cached to resume.")

    gen_output_path = data_dir / args.gen_filename
    print(f"Loading generated ouputs from {str(gen_output_path)}...")
    with open(gen_output_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    dataset = Dataset.from_dict(dataset)
    print("Loaded successfully")

    cache = {}
    if resume:
        with output_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                key = ", ".join(part.strip() for part in str(obj["id"]).split(","))
                val = obj["result"]
                if val not in (None, "None"):
                    cache[key] = int(val)

    client = OpenAI() if config.scorer.type.lower() == "openai" else None
    preference_scorer = get_preference_scorer(config.scorer, openai_client=client)
    comparisons = [
        pair
        for pair in generate_comparisons(dataset, preference_scorer)
        if pair["id"] not in cache
    ]
    if resume and not comparisons:
        print(f"No remaining comparisons in {output_path}")
        return

    if not is_preference_two_step(config.scorer):
        print("Labeling data...")
        compared = preference_scorer.compare_batch(comparisons)
        print("Labeled successfully.")
    else:
        print("Creating jsonl file for request...")
        requests = preference_scorer.compare_batch_0(comparisons)
        print("jsonl file created")

        base_path = get_filename(
            "request",
            config.scorer.type,
            suffix="",
        )
        print(
            f"Saving jsonl request to {data_dir / base_path} ({len(requests)} files)..."
        )

        paths = []
        for i, request in enumerate(requests):
            request_filename = get_filename(
                str(i).zfill(len(str(len(requests) - 1))), suffix=".jsonl"
            )
            request_output_path = data_dir / base_path / request_filename

            paths.append(str(request_output_path))
            with artifact_writer(request_output_path) as f:
                for item in request:
                    line = json.dumps(item, ensure_ascii=False)
                    f.write(line + "\n")
        print("Saved successfully")

        print("Processing Batch...")
        batch_result = preference_scorer.compare_batch_1(paths)
        print("Batches processed; summary:")
        for key, val in batch_result.items():
            print(f"  {key}: {val}")

        print("Parsing Batch for preference...")
        compared = preference_scorer.compare_batch_2()
        print("Batch file Parsed")

    print(f"Saving result to {output_path}...")
    with artifact_writer(output_path, replace=resume) as f:
        for pair, result in zip(comparisons, compared, strict=True):
            f.write(json.dumps({"id": pair["id"], "result": result}) + "\n")
        for pair_id, result in cache.items():
            f.write(json.dumps({"id": pair_id, "result": result}) + "\n")
    print("Saved successfully.")


if __name__ == "__main__":
    main()
