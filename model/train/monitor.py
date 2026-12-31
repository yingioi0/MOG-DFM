"""
Training monitor: metric logging, threshold diagnostics, curve plotting, CSV export.
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import LOG_DIR

def _smooth(values, window=5):
    """Smooth values with a moving average."""
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="same")

class TrainMonitor:
    def __init__(self, tag="dcfm", log_dir=LOG_DIR):
        """Set up the monitor and log directory."""
        self.tag = tag
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.history = {}
        self.key_epochs = {}
        self.warned = set()

    def log(self, epoch, metrics):
        """Record metrics for one epoch."""
        for name, value in metrics.items():
            self.history.setdefault(name, []).append(float(value))
            self.key_epochs.setdefault(name, []).append(int(epoch))

    def log_diag(self, epoch, metrics):
        """Record diagnostic metrics for one epoch."""
        self.log(epoch, {f"diag_{name}": value for name, value in metrics.items()})

    def diagnose(self, epoch, metrics):
        """Check training metrics and print warnings."""
        if epoch < 5:
            return []
        warnings = []
        checks = [
            ("cys_high", metrics.get("cys_frac", 0) > 0.25,
             f"Cys fraction {metrics.get('cys_frac', 0):.1%} too high (>25%)"),
            ("lys_high", metrics.get("lys_frac", 0) > 0.35,
             f"Lys fraction {metrics.get('lys_frac', 0):.1%} too high (>35%)"),
            ("len_short", metrics.get("mean_len", 20) < 6,
             f"mean length {metrics.get('mean_len', 0):.1f} too short (<6)"),
            ("len_long", metrics.get("mean_len", 0) > 40,
             f"mean length {metrics.get('mean_len', 0):.1f} too long (>40)"),
            ("low_uniq", metrics.get("unique_frac", 1) < 0.2,
             f"unique fraction {metrics.get('unique_frac', 1):.1%} too low (<20%)"),
            ("loss_nan", np.isnan(metrics.get("loss", 0)),
             "loss is NaN"),
            ("loss_explode", metrics.get("loss", 0) > 20,
             f"loss={metrics.get('loss', 0):.2f} too large (>20)"),
        ]
        for warning_key, triggered, message in checks:
            if triggered and warning_key not in self.warned:
                warnings.append(message)
                self.warned.add(warning_key)
                print(f"    [monitor] {message}")
        return warnings

    def diagnose_meta(self, epoch, task_stats):
        """Check meta-learning metrics and print warnings."""
        if epoch < 5:
            return []
        warnings = []
        query_losses = [stats[1] for stats in task_stats.values()]
        support_losses = [stats[0] for stats in task_stats.values()]
        if len(query_losses) > 1:
            std_ratio = np.std(query_losses) / (np.mean(query_losses) + 1e-8)
            if std_ratio > 0.5 and "task_imbalance" not in self.warned:
                warnings.append(
                    f"query-loss std/mean across tasks = {std_ratio:.2f} (>0.5)"
                )
                self.warned.add("task_imbalance")
                print(f"    [monitor] {warnings[-1]}")

        avg_gap = np.mean([
            support - query
            for support, query in zip(support_losses, query_losses)
        ])
        if avg_gap < -0.1 and "overfit_support" not in self.warned:
            warnings.append(
                f"support-query gap = {avg_gap:.3f} < -0.1, possible overfitting"
            )
            self.warned.add("overfit_support")
            print(f"    [monitor] {warnings[-1]}")

        return warnings

    def plot(self, save_path=None):
        """Plot metric curves and save the figure."""
        if save_path is None:
            save_path = os.path.join(self.log_dir, f"{self.tag}_curves.png")

        metric_names = list(self.history.keys())
        if not metric_names:
            return

        n_cols = 3
        n_rows = (len(metric_names) + n_cols - 1) // n_cols
        figure, axes = plt.subplots(
            n_rows, n_cols, figsize=(5 * n_cols, 3.2 * n_rows)
        )
        axes = np.array(axes).flatten()

        for index, name in enumerate(metric_names):
            values = self.history[name]
            axis = axes[index]
            epochs = self.key_epochs.get(name) or list(range(1, len(values) + 1))
            axis.plot(epochs, values, alpha=0.35, color="C0", linewidth=0.8)
            if len(values) >= 5:
                axis.plot(
                    epochs, _smooth(values, 5), color="C0", linewidth=1.8,
                    label="smoothed",
                )
            axis.set_title(name, fontsize=10)
            axis.set_xlabel("Epoch")
            axis.grid(alpha=0.3)

        for index in range(len(metric_names), len(axes)):
            axes[index].axis("off")

        plt.tight_layout()
        plt.savefig(save_path, dpi=120)
        plt.close()
        print(f"curves: {save_path}")

    def save_csv(self):
        """Write the plotted data as CSV."""
        path = os.path.join(self.log_dir, f"{self.tag}_history.csv")
        series = {
            name: dict(zip(self.key_epochs[name], values))
            for name, values in self.history.items()
        }
        epochs = sorted({epoch for values in series.values() for epoch in values})
        metric_names = sorted(series)
        with open(path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["epoch"] + metric_names)
            for epoch in epochs:
                writer.writerow(
                    [epoch] + [
                        f"{series[name][epoch]:.6g}" if epoch in series[name] else ""
                        for name in metric_names
                    ]
                )
        print(
            f"history: {path} ({len(epochs)} rows, {len(metric_names)} metrics)"
        )
        return path
