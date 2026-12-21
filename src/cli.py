import argparse
from importlib import import_module

COMMANDS = {
    "generate": ("src.prepare_data.generate_output", "Generate candidate responses"),
    "compare": ("src.prepare_data.preprocess_comparisons", "Score response pairs"),
    "build": ("src.prepare_data.prepare_data", "Build DPO data from cached scores"),
    "train": ("src.train.dpo", "Train a DPO model"),
    "validate": ("src.validate.calculate_win_rate", "Evaluate model checkpoints"),
}


def main():
    parser = argparse.ArgumentParser(description="Run a FASO experiment stage")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text) in COMMANDS.items():
        subparsers.add_parser(name, help=help_text, add_help=False)
    args, stage_args = parser.parse_known_args()
    module_name, _ = COMMANDS[args.command]
    import_module(module_name).main(stage_args)
