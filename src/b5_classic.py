"""Bài 5 (5A→5C) — Học máy cổ điển: LogReg, Gaussian NB, k-NN, SVM-RBF, Random Forest, PCA, K-means.

Ngày 1–2: baseline gray-2304 + k-NN và ablation tiền xử lý (`--baseline`, `--ablation`).
Ngày 4  : bảng chính 5 bộ phân loại × 4 tổ hợp đặc trưng (`--day4`), dùng splits.json (train/val/test
          THEO TRACK). Mọi mô hình là Pipeline(StandardScaler, clf) -> scaler chỉ fit trên train.

Chạy:
    python src/b5_classic.py --baseline     # Ngày 1
    python src/b5_classic.py --ablation     # Ngày 2
    python src/b5_classic.py --day4         # Ngày 4: results.csv, gridsearch, PCA, K-means, CM, lỗi
"""
from __future__ import annotations

import io
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_data import (FIG_DIR, ROOT, SEED, SUBSET_DIR, TAB_DIR,  # noqa: E402
                     load_splits, load_subset)
from evaluate import append_result, metrics, save_confusion  # noqa: E402

MODEL_DIR = ROOT / "data" / "models"
RESULTS = TAB_DIR / "results.csv"


# ===================================================================== Ngày 1: baseline
def gray_flat(X: np.ndarray) -> np.ndarray:
    """(N,48,48,3) RGB uint8 -> (N,2304) float32 [0,1]."""
    G = np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in X])
    return G.reshape(len(G), -1).astype(np.float32) / 255.0


def run_knn(F, y, tr, te, k=3):
    clf = KNeighborsClassifier(n_neighbors=k)      # Euclid, bỏ phiếu đều
    t0 = time.time()
    clf.fit(F[tr], y[tr])
    pred = clf.predict(F[te])
    return pred, time.time() - t0


def run_baseline() -> None:
    X, y, split, meta = load_subset()
    F = gray_flat(X)
    names = pd.read_csv(SUBSET_DIR / "classes.csv")["name"].tolist()
    out = TAB_DIR / "baseline.csv"
    pred, sec = run_knn(F, y, split["train"], split["test"])
    m = metrics(y[split["test"]], pred)
    append_result(out, {"experiment": "baseline_gray2304_knn3", "split": "track",
                        "n_train": len(split["train"]), "n_test": len(split["test"]),
                        "dim": F.shape[1], **m, "seconds": round(sec, 2)})
    save_confusion(y[split["test"]], pred, names, FIG_DIR / "fig_cm_baseline.png",
                   f"Baseline gray-2304 + k-NN(3), chia theo track — acc {m['accuracy']:.3f}")
    tr, te = train_test_split(np.arange(len(y)), test_size=len(split["test"]),
                              stratify=y, random_state=SEED)
    pred2, sec2 = run_knn(F, y, tr, te)
    append_result(out, {"experiment": "baseline_gray2304_knn3_randomsplit", "split": "random(leaky)",
                        "n_train": len(tr), "n_test": len(te), "dim": F.shape[1],
                        **metrics(y[te], pred2), "seconds": round(sec2, 2)})
    print(pd.read_csv(out).to_string(index=False))


# ===================================================================== Ngày 2: ablation
ABLATION = {   # tên thí nghiệm -> cfg của b3_preprocess.preprocess ({} = không tiền xử lý)
    "baseline_gray2304_knn3": {},
    "pre_median3": {"denoise": "median3"},
    "pre_gauss5": {"denoise": "gauss5_s1"},
    "pre_auto_gamma": {"auto_gamma": True},
    "pre_equalize": {"contrast": "equalize"},
    "pre_clahe": {"contrast": "clahe"},
    "pre_normalize": {"contrast": "normalize"},
    "pre_median3_equalize": {"denoise": "median3", "contrast": "equalize"},
    "pre_median3_normalize": {"denoise": "median3", "contrast": "normalize"},
}


def run_ablation() -> pd.DataFrame:
    """k-NN(3) trên gray-2304, chia theo track, đổi duy nhất bước tiền xử lý."""
    from b3_preprocess import preprocess
    X, y, split, meta = load_subset()
    out = TAB_DIR / "ablation.csv"
    for name, cfg in ABLATION.items():
        F = gray_flat(np.stack([preprocess(x, cfg) for x in X]))
        pred, sec = run_knn(F, y, split["train"], split["test"])
        append_result(out, {"experiment": name, "cfg": json.dumps(cfg), "features": "gray2304",
                            "classifier": "knn3", "split": "track", **metrics(y[split["test"]], pred),
                            "seconds": round(sec, 2)})
    df = pd.read_csv(out)
    df = df[df["experiment"].isin(ABLATION)]
    base = df.loc[df["experiment"] == "baseline_gray2304_knn3", "accuracy"].item()
    df["delta_acc_vs_baseline"] = (df["accuracy"] - base).round(4)
    df.to_csv(out, index=False)
    return df


# ===================================================================== Ngày 4
FEATURE_SETS = {"color_hsv": ["hsv"], "lbp": ["lbp"], "hog": ["hog"], "hog_lbp_hsv": ["hog", "lbp", "hsv"]}


def classifiers() -> dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.svm import SVC
    return {
        "logreg": LogisticRegression(C=1.0, max_iter=3000),
        "gauss_nb": GaussianNB(),
        "knn3": KNeighborsClassifier(n_neighbors=3),
        "svm_rbf": SVC(C=10, gamma="scale"),
        "random_forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED),
    }


def pipe(clf, scale: bool = True, pca: int | None = None):
    """StandardScaler (+PCA) + clf trong MỘT pipeline: .fit(X_train) chỉ học mean/std từ train."""
    from sklearn.decomposition import PCA
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    steps = ([StandardScaler()] if scale else []) + ([PCA(pca, random_state=SEED)] if pca else []) + [clf]
    return make_pipeline(*steps)


def load_feature_set(name: str) -> np.ndarray:
    from b4_features import load_features
    return np.hstack([load_features(n) for n in FEATURE_SETS[name]])


def model_bytes(model) -> int:
    buf = io.BytesIO()
    pickle.dump(model, buf)
    return buf.tell()


def fit_eval(model, F, y, sp) -> dict:
    """Fit trên train; đo val (để chọn cấu hình) và test (để báo cáo); thời gian dự đoán / ảnh."""
    t0 = time.perf_counter()
    model.fit(F[sp["train"]], y[sp["train"]])
    t_fit = time.perf_counter() - t0
    pv = model.predict(F[sp["val"]])
    t0 = time.perf_counter()
    pt = model.predict(F[sp["test"]])
    t_pred = time.perf_counter() - t0
    mv, mt = metrics(y[sp["val"]], pv), metrics(y[sp["test"]], pt)
    return {"val_accuracy": mv["accuracy"], "val_macro_f1": mv["macro_f1"],
            "accuracy": mt["accuracy"], "macro_f1": mt["macro_f1"],
            "fit_s": round(t_fit, 2), "predict_ms_per_img": round(1000 * t_pred / len(sp["test"]), 4),
            "model_kb": round(model_bytes(model) / 1024, 1), "_pred": pt}


def run_main_table(y, sp) -> tuple[pd.DataFrame, dict]:
    """20 dòng: 5 bộ phân loại × 4 tổ hợp đặc trưng (+ 1 dòng đối chứng SVM không chuẩn hóa)."""
    preds = {}
    for fs in FEATURE_SETS:
        F = load_feature_set(fs)
        for cname, clf in classifiers().items():
            r = fit_eval(pipe(clf), F, y, sp)
            preds[(fs, cname)] = r.pop("_pred")
            append_result(RESULTS, {"experiment": f"{cname}__{fs}", "day": 4, "features": fs, "dim": F.shape[1],
                                    "classifier": cname, "scaler": True, **r})
            print(f"  {fs:12s} {cname:14s} acc {r['accuracy']:.4f}  F1 {r['macro_f1']:.4f}  "
                  f"fit {r['fit_s']}s  pred {r['predict_ms_per_img']} ms/ảnh")
    # đối chứng bẫy: SVM-RBF KHÔNG chuẩn hóa trên 1527 chiều
    from sklearn.svm import SVC
    F = load_feature_set("hog_lbp_hsv")
    r = fit_eval(pipe(SVC(C=10, gamma="scale"), scale=False), F, y, sp)
    r.pop("_pred")
    append_result(RESULTS, {"experiment": "svm_rbf__hog_lbp_hsv__NO_SCALER", "day": 4, "features": "hog_lbp_hsv",
                            "dim": F.shape[1], "classifier": "svm_rbf", "scaler": False, **r})
    run_scaler_demo(y, sp)
    return pd.read_csv(RESULTS), preds


def run_scaler_demo(y, sp) -> None:
    """Bẫy chuẩn hóa xuất hiện khi các khối đặc trưng KHÁC THANG ĐO. HOG (0..0.2) ghép với
    histogram HSV để ở dạng SỐ ĐẾM (quên chia tổng, 0..2304): không chuẩn hóa thì khoảng cách
    RBF bị khối HSV (yếu nhất) chi phối hoàn toàn."""
    from sklearn.svm import SVC
    from b4_features import load_features
    F = np.hstack([load_features("hog"), load_features("hsv") * 48 * 48])
    for scale in (False, True):
        r = fit_eval(pipe(SVC(C=10, gamma="scale"), scale=scale), F, y, sp)
        r.pop("_pred")
        append_result(RESULTS, {"experiment": f"svm_rbf__hog+hsvCOUNTS__{'SCALER' if scale else 'NO_SCALER'}",
                                "day": 4, "features": "hog+hsv_counts", "dim": F.shape[1],
                                "classifier": "svm_rbf", "scaler": scale, **r})


def run_gridsearch(y, sp, fs: str) -> tuple[pd.DataFrame, object]:
    """GridSearchCV cho SVM trên TRAIN, GroupKFold(5) theo track -> fold không rò rỉ track."""
    from sklearn.model_selection import GridSearchCV, GroupKFold
    from sklearn.svm import SVC
    meta = pd.read_csv(SUBSET_DIR / "meta.csv")
    F = load_feature_set(fs)
    tr = sp["train"]
    gs = GridSearchCV(pipe(SVC()), {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 0.01, 0.001]},
                      scoring="f1_macro", cv=GroupKFold(n_splits=5), n_jobs=-1, return_train_score=False)
    t0 = time.time()
    gs.fit(F[tr], y[tr], groups=meta.loc[tr, "track"].to_numpy())
    cv = pd.DataFrame(gs.cv_results_)[["param_svc__C", "param_svc__gamma", "mean_test_score",
                                       "std_test_score", "rank_test_score", "mean_fit_time"]]
    cv.columns = ["C", "gamma", "cv_macro_f1_mean", "cv_macro_f1_std", "rank", "fit_s"]
    cv.insert(0, "features", fs)
    cv = cv.round(4).sort_values("rank")
    print(f"  GridSearch {fs}: {time.time() - t0:.0f}s, tốt nhất {gs.best_params_} CV F1 {gs.best_score_:.4f}")
    return cv, gs.best_params_


def run_pca_and_kmeans(y, sp, fs_best: str, svm_params: dict) -> None:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    meta = pd.read_csv(SUBSET_DIR / "meta.csv")
    X = load_subset()[0]

    # --- PCA 100 chiều: đo lại độ chính xác và tốc độ
    F = load_feature_set(fs_best)
    rows = []
    for dim in (None, 100):
        for cname, clf in (("knn3", KNeighborsClassifier(3)),
                           ("svm_rbf", SVC(C=svm_params["svc__C"], gamma=svm_params["svc__gamma"]))):
            m = pipe(clf, pca=dim)
            r = fit_eval(m, F, y, sp)
            r.pop("_pred")
            ev = float(m.named_steps["pca"].explained_variance_ratio_.sum()) if dim else 1.0
            rows.append({"features": fs_best, "dim": dim or F.shape[1], "classifier": cname,
                         "explained_var": round(ev, 4), **r})
    pd.DataFrame(rows).to_csv(TAB_DIR / "pca_speed.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    # --- PCA 2 chiều để vẽ: fit trên train
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"red_circle": "#d62728", "triangle": "#ff7f0e", "blue_circle": "#1f77b4", "special": "#7f7f7f"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, fs in zip(axes, ("color_hsv", "hog", "hog_lbp_hsv")):
        Fs = load_feature_set(fs)
        sc = StandardScaler().fit(Fs[sp["train"]])
        p = PCA(2, random_state=SEED).fit(sc.transform(Fs[sp["train"]]))
        Z = p.transform(sc.transform(Fs[sp["test"]]))
        g = meta.loc[sp["test"], "group"].to_numpy()
        for grp, c in colors.items():
            ax.scatter(Z[g == grp, 0], Z[g == grp, 1], s=5, c=c, alpha=0.6, label=grp)
        ax.set_title(f"PCA 2D — {fs} (giải thích {p.explained_variance_ratio_.sum():.0%} phương sai)", fontsize=10)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    axes[0].legend(markerscale=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_pca.png", dpi=140)
    plt.close(fig)

    # --- K-means k=15 so với nhãn thật, nhóm hình/màu, và độ sáng
    bright = np.array([x.mean() for x in X])
    bright_bin = np.digitize(bright, np.quantile(bright, [1 / 3, 2 / 3]))
    rows, km_labels = [], {}
    for fs in ("color_hsv", "lbp", "hog", "hog_lbp_hsv"):
        Fs = StandardScaler().fit_transform(load_feature_set(fs))
        km = KMeans(15, n_init=10, random_state=SEED).fit(Fs)
        km_labels[fs] = km.labels_
        rows.append({"features": fs,
                     "ARI_vs_class": adjusted_rand_score(y, km.labels_),
                     "NMI_vs_class": normalized_mutual_info_score(y, km.labels_),
                     "ARI_vs_group4": adjusted_rand_score(meta["group"], km.labels_),
                     "NMI_vs_group4": normalized_mutual_info_score(meta["group"], km.labels_),
                     "NMI_vs_brightness3": normalized_mutual_info_score(bright_bin, km.labels_)})
    km_tab = pd.DataFrame(rows).round(4)
    km_tab.to_csv(TAB_DIR / "kmeans.csv", index=False)
    print(km_tab.to_string(index=False))

    # hình: mỗi cụm (HOG) 10 ảnh + độ sáng TB + lớp chiếm đa số
    names = pd.read_csv(SUBSET_DIR / "classes.csv")["name"].tolist()
    lab = km_labels["hog"]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(15, 10, figsize=(10, 17))
    for c in range(15):
        idx = np.flatnonzero(lab == c)
        maj = np.bincount(y[idx], minlength=15)
        for j, i in enumerate(rng.choice(idx, min(10, len(idx)), replace=False)):
            axes[c, j].imshow(X[i])
        for a in axes[c]:
            a.axis("off")
        axes[c, 0].set_title(f"cụm {c}: n={len(idx)}, sáng TB {bright[idx].mean():.0f}, "
                             f"đa số '{names[maj.argmax()]}' {maj.max() / len(idx):.0%}",
                             fontsize=7, loc="left", x=0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_kmeans.png", dpi=110)
    plt.close(fig)


def run_errors(y, sp, pred, title: str) -> pd.DataFrame:
    """Confusion matrix + 10 cặp (thật -> đoán) bị lẫn nhiều nhất + ảnh ghép các ca sai."""
    from sklearn.metrics import confusion_matrix
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    X = load_subset()[0]
    names = pd.read_csv(SUBSET_DIR / "classes.csv")["name"].tolist()
    yt = y[sp["test"]]
    save_confusion(yt, pred, names, FIG_DIR / "fig_cm.png", title)
    cm = confusion_matrix(yt, pred, labels=range(15))
    off = cm.copy()
    np.fill_diagonal(off, 0)
    order = np.dstack(np.unravel_index(np.argsort(-off.ravel()), off.shape))[0][:10]
    pairs = pd.DataFrame([{"true": names[a], "pred": names[b], "count": int(off[a, b]),
                           "pct_of_true_class": round(100 * off[a, b] / cm[a].sum(), 1)}
                          for a, b in order if off[a, b] > 0])
    pairs.to_csv(TAB_DIR / "confused_pairs.csv", index=False)
    fig, axes = plt.subplots(len(pairs), 6, figsize=(9, 1.6 * len(pairs)), squeeze=False)
    for r, (a, b) in enumerate(order[:len(pairs)]):
        ids = sp["test"][(yt == a) & (pred == b)][:6]
        for j in range(6):
            axes[r, j].axis("off")
            if j < len(ids):
                axes[r, j].imshow(X[ids[j]])
        axes[r, 0].set_title(f"{r + 1}. thật '{names[a]}' -> đoán '{names[b]}' ({off[a, b]} ảnh)",
                             fontsize=8, loc="left", x=0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_errors.png", dpi=120)
    plt.close(fig)
    return pairs


def run_day4() -> None:
    X, y, _, meta = load_subset()
    sp = load_splits()
    print("== 5 bộ phân loại × 4 tổ hợp đặc trưng")
    res, preds = run_main_table(y, sp)

    day4 = res[(res["day"] == 4) & (res["scaler"] == True)]   # noqa: E712
    best = day4.sort_values("val_macro_f1", ascending=False).iloc[0]      # CHỌN THEO VAL, không theo test
    print(f"== Cấu hình tốt nhất theo val: {best['experiment']}")

    print("== GridSearchCV SVM")
    cvs, best_params = [], {}
    for fs in ("hog", "hog_lbp_hsv"):
        cv, bp = run_gridsearch(y, sp, fs)
        cvs.append(cv)
        best_params[fs] = bp
    pd.concat(cvs).to_csv(TAB_DIR / "gridsearch_svm.csv", index=False)

    # SVM đã tinh chỉnh -> 1 dòng results.csv, lưu model cho Ngày 5
    from sklearn.svm import SVC
    import joblib
    tuned = {}
    for fs, bp in best_params.items():
        F = load_feature_set(fs)
        m = pipe(SVC(C=bp["svc__C"], gamma=bp["svc__gamma"]))
        r = fit_eval(m, F, y, sp)
        tuned[fs] = (r["val_macro_f1"], r.pop("_pred"), m, bp)
        append_result(RESULTS, {"experiment": f"svm_rbf_tuned__{fs}", "day": 4, "features": fs, "dim": F.shape[1],
                                "classifier": f"svm_rbf C={bp['svc__C']} gamma={bp['svc__gamma']}",
                                "scaler": True, **r})
    fs_svm = max(tuned, key=lambda k: tuned[k][0])
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": tuned[fs_svm][2], "features": fs_svm}, MODEL_DIR / "svm_best.joblib")

    print("== PCA + K-means")
    run_pca_and_kmeans(y, sp, fs_svm, tuned[fs_svm][3])

    # confusion matrix của cấu hình tốt nhất theo val trong toàn bộ Ngày 4 (kể cả SVM tinh chỉnh)
    res = pd.read_csv(RESULTS)
    d4 = res[(res["day"] == 4) & (res["scaler"] == True)]                   # noqa: E712
    top = d4.sort_values("val_macro_f1", ascending=False).iloc[0]
    if top["experiment"].startswith("svm_rbf_tuned"):
        pred = tuned[top["features"]][1]
    else:
        pred = preds[(top["features"], top["classifier"])]
    pairs = run_errors(y, sp, pred, f"{top['experiment']} — test acc {top['accuracy']:.3f}, "
                                    f"macro F1 {top['macro_f1']:.3f}")
    print(pairs.to_string(index=False))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--day4", action="store_true")
    a = ap.parse_args()
    if a.ablation:
        print(run_ablation().drop(columns=["timestamp"]).to_string(index=False))
    if a.day4:
        run_day4()
    if a.baseline or not (a.ablation or a.day4):
        run_baseline()


if __name__ == "__main__":
    main()
