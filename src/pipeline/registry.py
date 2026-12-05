"""Typed model option parsers paired with lazily invoked execution handlers."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from src.models.contracts import HIDDEN_ACTIVATIONS, TARGETS, is_forbidden_predictor
from src.pipeline.config import ModelConfig, PreparedModel, parse_integer, parse_number

type OptionValue = int | float | str | tuple[int, ...] | tuple[str, ...] | Path | None
type ModelOptions = Mapping[str, OptionValue]


@dataclass(frozen=True)
class ModelStep[OptionsT]:
    """Pair a validated model configuration and typed options with its handler."""

    config: ModelConfig
    options: OptionsT
    handler: Callable[[ModelConfig, OptionsT], int | None]

    def execute(self) -> int | None:
        """Invoke the paired handler and return its exit status, or None for success."""
        return self.handler(self.config, self.options)


class ModelRegistry:
    """Each registration preserves its parser/handler type pairing in a closure."""

    def __init__(self) -> None:
        """Create an empty registry of model-type preparation callbacks."""
        self._prepare: dict[
            str, Callable[[ModelConfig, Mapping[str, str]], PreparedModel]
        ] = {}

    def register[OptionsT](
        self,
        model_type: str,
        parse_options: Callable[[ModelConfig, Mapping[str, str]], OptionsT],
        handler: Callable[[ModelConfig, OptionsT], int | None],
    ) -> None:
        """Register a unique model type and close its option parser over its handler."""
        if not re.fullmatch(r"[a-z][a-z0-9_]*", model_type):
            raise ValueError("Model type must match [a-z][a-z0-9_]*")
        if model_type in self._prepare:
            raise ValueError(f"Model type already registered: {model_type}")
        if not callable(parse_options) or not callable(handler):
            raise TypeError(
                "A model registration requires callable option parser and handler"
            )

        def prepare(config: ModelConfig, raw: Mapping[str, str]) -> PreparedModel:
            """Parse an isolated read-only option mapping and bind it to the handler."""
            options = parse_options(config, MappingProxyType(dict(raw)))
            return ModelStep(config, options, handler)

        self._prepare[model_type] = prepare

    def prepare(self, config: ModelConfig, raw: Mapping[str, str]) -> PreparedModel:
        """Prepare a model using its registered type parser; reject unknown types."""
        try:
            prepare = self._prepare[config.model_type]
        except KeyError as error:
            raise ValueError(f"Unknown model type: {config.model_type}") from error
        return prepare(config, raw)


def _validate(
    config: ModelConfig,
    raw: Mapping[str, str],
    allowed: set[str],
) -> None:
    """Reject unsupported targets, forbidden predictor columns and unknown options."""
    if config.target_column not in TARGETS:
        raise ValueError(
            f"Model {config.id} ({config.model_type}) targetColumn must be one of "
            + ", ".join(TARGETS)
        )
    if any(is_forbidden_predictor(column) for column in config.features):
        raise ValueError(
            "Patient IDs and postoperative/outcome columns cannot be predictor features"
        )
    unknown = raw.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown option for {config.model_type}: {min(unknown)}")


def _rosenblatt_options(config: ModelConfig, raw: Mapping[str, str]) -> ModelOptions:
    """Validate Rosenblatt target/options and return immutable training settings."""
    _validate(
        config, raw, {"epochs", "threshold", "clamped"}
    )
    clamped = raw.get("clamped", "false")
    if clamped not in {"true", "false", "1", "0"}:
        raise ValueError("option clamped must be true, false, 1 or 0")
    return MappingProxyType(
        {
            "epochs": parse_integer(
                raw.get("epochs", "100"), "option epochs", minimum=1
            ),
            "threshold": parse_number(raw.get("threshold", "0"), "option threshold"),
            "clamped": clamped in {"true", "1"},
        }
    )


def _gradient_options(raw: Mapping[str, str]) -> dict[str, OptionValue]:
    """Parse common minibatch optimizer settings from a model option mapping."""
    return {
        "epochs": parse_integer(raw.get("epochs", "1000"), "option epochs", minimum=1),
        "learning_rate": parse_number(
            raw.get("learning_rate", "0.05"),
            "option learning_rate",
            minimum=0,
            exclusive_minimum=True,
        ),
        "batch_size": parse_integer(
            raw.get("batch_size", "32"), "option batch_size", minimum=1
        ),
        "tolerance": parse_number(
            raw.get("tolerance", "0"), "option tolerance", minimum=0
        ),
    }


def _ini_options(config: ModelConfig, raw: Mapping[str, str]) -> ModelOptions | None:
    """Resolve an authoritative classifier INI/profile, optionally preflight it, or return None."""
    if "config" not in raw:
        if "profile" in raw:
            raise ValueError("option profile requires config")
        return None
    _validate(config, raw, set(raw))
    if raw.keys() - {"config", "profile"}:
        raise ValueError(
            "Model INI is authoritative; cannot combine config with inline training options"
        )
    path = Path(raw["config"])
    if not path.is_absolute():
        path = (config.source_dir or Path.cwd()) / path
    ini_path = path.resolve()
    profile = raw.get("profile", config.model_type)
    if config.run:
        from src.models.config import load_classifier_settings

        load_classifier_settings(
            ini_path, model_type=config.model_type, profile=profile
        )
    options: dict[str, OptionValue] = {"model_config": ini_path, "profile": profile}
    return MappingProxyType(options)


def _logistic_options(config: ModelConfig, raw: Mapping[str, str]) -> ModelOptions:
    """Return validated INI-backed or inline logistic-regression settings."""
    configured = _ini_options(config, raw)
    if configured is not None:
        return configured
    _validate(
        config,
        raw,
        {"epochs", "learning_rate", "batch_size", "tolerance", "l2"},
    )
    options = _gradient_options(raw)
    options["l2"] = parse_number(raw.get("l2", "0"), "option l2", minimum=0)
    return MappingProxyType(options)


def _multioutput_options(config: ModelConfig, raw: Mapping[str, str]) -> ModelOptions:
    """Return validated INI-backed or inline multi-output perceptron settings."""
    configured = _ini_options(config, raw)
    if configured is not None:
        return configured
    _validate(config, raw, {"epochs", "learning_rate"})
    return MappingProxyType(
        {
            "epochs": parse_integer(
                raw.get("epochs", "1000"), "option epochs", minimum=1
            ),
            "learning_rate": parse_number(
                raw.get("learning_rate", "0.05"),
                "option learning_rate",
                minimum=0,
                exclusive_minimum=True,
            ),
        }
    )


def _multilayer_options(config: ModelConfig, raw: Mapping[str, str]) -> ModelOptions:
    """Return validated INI-backed or inline multilayer perceptron settings."""
    configured = _ini_options(config, raw)
    if configured is not None:
        return configured
    _validate(
        config,
        raw,
        {
            "epochs",
            "learning_rate",
            "batch_size",
            "tolerance",
            "hidden_layers",
            "activation",
        },
    )
    options = _gradient_options(raw)
    options["hidden_layers"] = tuple(
        parse_integer(value.strip(), "option hidden_layers", minimum=1)
        for value in raw.get("hidden_layers", "16").split(",")
    )
    activation = raw.get("activation", "relu")
    if activation not in HIDDEN_ACTIVATIONS:
        raise ValueError(
            "option activation must be one of: " + ", ".join(HIDDEN_ACTIVATIONS)
        )
    options["activation"] = activation
    return MappingProxyType(options)


def _fit_model(config: ModelConfig, options: ModelOptions) -> int:
    """Call the classifier trainer with prepared settings and return success."""
    # This import must not make disabled templates depend on a training backend.
    from src.models.classification import fit

    fit(
        config.input_matrix,
        config.output_dir,
        model_type=config.model_type,
        target_column=config.target_column,
        features=config.features,
        train_fraction=config.train_fraction,
        seed=config.seed,
        evidence_filter=config.evidence_filter,
        **options,
    )
    return 0


def create_default_registry() -> ModelRegistry:
    """Build the registry of supported model parsers and training handlers."""
    registry = ModelRegistry()
    registry.register("rosenblatt_perceptron", _rosenblatt_options, _fit_model)
    registry.register("logistic_regression", _logistic_options, _fit_model)
    registry.register("multilayer_perceptron", _multilayer_options, _fit_model)
    registry.register("multi_output_perceptron", _multioutput_options, _fit_model)
    return registry
