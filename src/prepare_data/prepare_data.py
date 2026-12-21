import argparse
import json

from datasets import Dataset
from omegaconf import OmegaConf

from src.prepare_data.preference_builders import get_preference_builder
from src.prepare_data.preference_scorers import CachedPreferenceScorer
from src.utils.artifacts import artifact_writer
from src.utils.paths import resource_path


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "config_path", help="YAML path relative to CONFIG_ROOT, or an absolute path"
    )
    parser.add_argument(
        "gen_filename", help="Generation JSON path relative to dataset_output_dir"
    )
    parser.add_argument(
        "comp_filename", help="Comparison JSONL path relative to dataset_output_dir"
    )
    args = parser.parse_args(argv)

    config = OmegaConf.load(resource_path("CONFIG_ROOT", "config") / args.config_path)
    data_dir = resource_path("DATA_ROOT", "dataset") / config.dataset_output_dir
    output_path = data_dir / config.output_filename
    if output_path.exists():
        parser.error(f"Output already exists: {output_path}")

    gen_output_path = data_dir / args.gen_filename
    print(f"Loading generated ouputs from {str(gen_output_path)}...")
    with open(gen_output_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    dataset = Dataset.from_dict(dataset)
    print("Loaded successfully")

    print("Starting labeling...")
    comparison_file = data_dir / args.comp_filename

    preference_scorer = CachedPreferenceScorer(str(comparison_file))
    preference_builder = get_preference_builder(config.builder, preference_scorer)

    comparisons = preference_builder.generate_comparisons(dataset)
    compared = preference_scorer.compare_batch(comparisons)
    result = preference_builder.build_with_comparisons(compared)
    print("Labeled successfully.")

    print(f"Saving result to {str(output_path)}...")
    with artifact_writer(output_path) as f:
        json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)
    print("Saved successfully.")


if __name__ == "__main__":
    main()
