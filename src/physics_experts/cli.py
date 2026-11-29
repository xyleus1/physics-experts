"""Single entry point for the experiment; load GPU dependencies only when needed."""

import argparse
import importlib
import sys

COMMANDS = {
    "parity": "parity",
    "layouts": "layouts",
    "collect": "collector",
    "oracle": "pilot",
    "validate": "validation",
    "train": "training",
    "evaluate": "evaluation",
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="physics-experts", description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    command = parser.parse_args(args[:1]).command
    module = importlib.import_module(f".{COMMANDS[command]}", __package__)
    if command == "train":
        train_parser = argparse.ArgumentParser(prog="physics-experts train")
        module.add_arguments(train_parser)
        module.run(train_parser.parse_args(args[1:]))
        return
    return module.main(args[1:])


if __name__ == "__main__":
    main()
