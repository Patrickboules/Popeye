"""Command-line entry point: ``python -m popeye.training.train --data-dir ... --out-dir ...``."""

from __future__ import annotations

import argparse
from dataclasses import fields

from ..modeling.model_config import ModelConfig
from .train_config import TrainConfig
from .trainer import Trainer


class TrainCLI:
    """Builds a TrainConfig from command-line flags (one flag per TrainConfig field)."""

    def parse(self, argv: list[str] | None = None) -> TrainConfig:
        defaults = TrainConfig()
        parser = argparse.ArgumentParser(description="Pre-train POPEYE.")
        for f in fields(TrainConfig):
            default = getattr(defaults, f.name)
            flag = "--" + f.name.replace("_", "-")
            if isinstance(default, bool):
                parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=default)
            else:
                parser.add_argument(flag, type=type(default), default=default)
        return TrainConfig(**vars(parser.parse_args(argv)))

    def run(self, argv: list[str] | None = None) -> None:
        Trainer(ModelConfig.from_tokenizer(), self.parse(argv)).train()


if __name__ == "__main__":
    TrainCLI().run()
