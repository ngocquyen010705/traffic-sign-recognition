"""Đánh giá: metric chuẩn + ghi bảng kết quả. Mọi con số báo cáo đi qua `append_result`."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def metrics(y_true, y_pred) -> dict:
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4)}


def append_result(csv_path: Path, row: dict) -> pd.DataFrame:
    """Ghi/cập nhật một dòng (khóa = cột 'experiment'); chạy lại script thì ghi đè dòng cũ."""
    row = {**row, "timestamp": dt.datetime.now().isoformat(timespec="seconds")}
    df = pd.read_csv(csv_path) if Path(csv_path).exists() else pd.DataFrame()
    if len(df) and "experiment" in df:
        df = df[df["experiment"] != row["experiment"]]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(csv_path, index=False)
    return df


def save_confusion(y_true, y_pred, labels, out_png: Path, title: str = "") -> np.ndarray:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=labels, yticklabels=labels, ax=ax, annot_kws={"size": 7})
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thật")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
    plt.setp(ax.get_yticklabels(), fontsize=7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return cm
