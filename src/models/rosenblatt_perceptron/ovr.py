"""One-vs-rest extension of the course Rosenblatt perceptron."""

from math import isfinite

from src.models.rosenblatt_perceptron.core import Perceptron, train


class RosenblattOneVsRest:
    """Independent binary Rosenblatt models with raw scores per class."""

    def __init__(self, classes, models):
        """Bind distinct integer classes to matching-width binary perceptrons,
        preserving the supplied class order.
        """
        classes = tuple(classes)
        if any(type(label) is not int for label in classes):
            raise ValueError("One-vs-rest classes must be integers")
        self.classes = classes
        self.models = tuple(models)
        if len(self.classes) < 2 or len(set(self.classes)) != len(self.classes):
            raise ValueError("One-vs-rest classes must be distinct and nonempty")
        if len(self.classes) != len(self.models):
            raise ValueError("One-vs-rest model count must match classes")
        if any(not isinstance(model, Perceptron) for model in self.models):
            raise ValueError("One-vs-rest models must be perceptrons")
        widths = {len(model.weights) for model in self.models}
        if len(widths) != 1 or not widths or next(iter(widths)) == 0:
            raise ValueError("One-vs-rest models must have matching feature widths")

    def decision_function(self, rows):
        """Return each feature row's raw perceptron scores in the declared class order.
        """
        return [[model.score(row) for model in self.models] for row in rows]

    def predict(self, rows):
        """Return the class with the largest raw score per feature row, breaking ties by
        declared class order.
        """
        scores = self.decision_function(rows)
        return [
            self.classes[max(range(len(row)), key=row.__getitem__)]
            for row in scores
        ]

    def to_dict(self):
        """Return classes and model parameters, with each weight list aliasing its perceptron's mutable weights."""
        return {
            "classes": list(self.classes),
            "models": [
                {
                    "weights": model.weights,
                    "bias": model.bias,
                    "threshold": model.threshold,
                }
                for model in self.models
            ],
        }

    @classmethod
    def from_dict(cls, payload):
        """Rebuild a class-ordered ensemble from saved finite weights, biases and
        thresholds; reject malformed payloads.
        """
        try:
            if not isinstance(payload, dict):
                raise TypeError
            classes = payload["classes"]
            entries = payload["models"]
            if not isinstance(classes, list) or not isinstance(entries, list):
                raise TypeError
            models = []
            for entry in entries:
                weights = entry["weights"]
                bias = float(entry["bias"])
                threshold = float(entry["threshold"])
                if not isinstance(weights, list):
                    raise TypeError
                weights = [float(weight) for weight in weights]
                if not all(isfinite(value) for value in [*weights, bias, threshold]):
                    raise ValueError
                models.append(Perceptron(weights, bias, threshold))
            return cls(classes, models)
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError("Malformed one-vs-rest model") from error


def train_one_vs_rest(X, y, classes, *, epochs=100, threshold=0.0, clamped=False):
    """Fit one signed Perceptron per class and return the ordered ensemble with each model's training statistics."""
    X, y, classes = list(X), list(y), list(classes)
    if len(X) != len(y) or not X or not classes:
        raise ValueError("Training requires nonempty aligned examples and classes")
    if any(type(label) is not int for label in classes) or len(set(classes)) != len(
        classes
    ):
        raise ValueError("Training classes must be distinct integers")
    if any(label not in classes for label in y):
        raise ValueError("Training labels must belong to declared classes")
    models = []
    statistics = []
    for label in classes:
        model, stats = train(
            X,
            [1 if value == label else -1 for value in y],
            epochs=epochs,
            threshold=threshold,
            clamped=clamped,
        )
        models.append(model)
        statistics.append(stats)
    return RosenblattOneVsRest(classes, models), statistics
