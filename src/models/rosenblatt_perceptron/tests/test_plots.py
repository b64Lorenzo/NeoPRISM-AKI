from src.models.rosenblatt_perceptron.core import train
from src.models.rosenblatt_perceptron.plots import charts
from src.models.rosenblatt_perceptron.plots.charts import save_training_plots, save_validation_plots
from src.models.rosenblatt_perceptron.validation.metrics import evaluate


class _PlotAxis:
    def __init__(self, owner):
        self.owner = owner

    def axis(self, *args, **kwargs):
        pass

    def text(self, *args, **kwargs):
        self.owner.text_calls += 1

    def set_title(self, *args, **kwargs):
        pass

    def set(self, **kwargs):
        pass

    def plot(self, *args, **kwargs):
        pass

    def grid(self, *args, **kwargs):
        pass

    def barh(self, *args, **kwargs):
        self.owner.bar_calls += 1

    def invert_yaxis(self):
        pass


class _PlotFigure:
    def tight_layout(self):
        pass

    def savefig(self, *args, **kwargs):
        pass


class _PlotStub:
    def __init__(self):
        self.subplot_calls = 0
        self.text_calls = 0
        self.bar_calls = 0

    def subplots(self, **kwargs):
        self.subplot_calls += 1
        return _PlotFigure(), _PlotAxis(self)

    def close(self, figure):
        pass


def test_epoch_history_and_csv(tmp_path):
    model, stats = train([[-2.0],[-1.0],[1.0],[2.0]],[-1,-1,1,1],epochs=20)
    history=stats["history"]
    assert len(history)==stats["epochs_run"]
    assert history[-1]["violations"]==0
    save_training_plots(history,tmp_path)
    assert (tmp_path/"epoch_history.csv").exists()

def test_holdout_plots_are_optional(tmp_path):
    y=[-1,1,-1,1]
    scores=[-2.0,2.0,-1.0,1.0]
    metrics=evaluate(y,[-1,1,-1,1],scores)
    save_validation_plots(y,scores,metrics,tmp_path)
    assert tmp_path.is_dir()


def test_raw_small_confusion_metrics_are_suppressed_at_plot_boundary(
    tmp_path, monkeypatch
):
    y_true = [1, 1]
    scores = [0.1, 0.2]
    metrics = evaluate(y_true, [1, 1], scores)
    assert "privacy_suppressed" not in metrics

    plot = _PlotStub()
    monkeypatch.setattr(charts, "_mpl", lambda: plot)
    paths = save_validation_plots(y_true, scores, metrics, tmp_path)

    assert len(paths) == 3
    assert plot.subplot_calls == 3
    assert plot.text_calls == 3
    assert plot.bar_calls == 0
