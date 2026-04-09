import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def _give_headroom(ax, y):
    if len(y) == 0:
        return
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return
    ymax = y.max()
    ax.set_ylim(bottom=min(0, ax.get_ylim()[0]), top=ymax * 1.18)

def plot_boxplot(s: pd.Series, path: str):
    plt.figure()
    vals = s.dropna().values
    plt.boxplot(vals, vert=True, showmeans=True)
    plt.title("Boxplot (Outlier Check)")
    ax = plt.gca(); _give_headroom(ax, vals)
    plt.savefig(path, bbox_inches="tight"); plt.close()

def plot_decomp(idx, trend, seas, resid, path: str):
    plt.figure(figsize=(9, 6))
    plt.subplot(3, 1, 1); plt.plot(idx, trend); plt.title("STL Trend")
    plt.subplot(3, 1, 2); plt.plot(idx, seas);  plt.title("STL Seasonality")
    plt.subplot(3, 1, 3); plt.plot(idx, resid); plt.title("STL Residual")
    plt.tight_layout(); plt.savefig(path, bbox_inches="tight"); plt.close()

def plot_actual_vs_pred(dates, y_true, y_pred, title, path):
    plt.figure()
    plt.plot(dates, y_true, label="Actual")
    plt.plot(dates, y_pred, label="Prediction")
    plt.title(title); plt.legend()
    ax = plt.gca(); _give_headroom(ax, np.r_[y_true, y_pred])
    plt.savefig(path, bbox_inches="tight"); plt.close()

def plot_hybrid_vs_actual(dates, y_true, y_arima=None, y_third=None,
                          title="", path="", third_label="HYBRID", second_label="ARIMA"):
    plt.figure()
    plt.plot(dates, y_true,  label="Actual")
    if y_arima is not None:
        plt.plot(dates, y_arima, label=second_label)
    if y_third is not None:
        plt.plot(dates, y_third, label=third_label)
    plt.title(title); plt.legend(); plt.tight_layout()
    ax = plt.gca(); _give_headroom(ax, np.r_[y_true, (y_arima if y_arima is not None else []), (y_third if y_third is not None else [])])
    plt.savefig(path, bbox_inches="tight"); plt.close()
