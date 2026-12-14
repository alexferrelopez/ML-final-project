"""Improved leak-free pre-detection models on the simpler-data benchmark.

Uses only data already present in detection_data.csv (and optionally ignition_cover.csv),
with zero same-day leakage:
1. Removes two noisy inputs (weather_distance, cap_de_setmana)
2. Adds pre-detection physical fire-weather features (air dryness / VPD, wind & gust spread risk,
   gustiness), weather jump vs. yesterday (temp_vs_prev, hr_vs_prev), and report hour (det_hour)
3. Uses unweighted, strongly regularized deeper trees (5-seed bagged HistGradientBoosting)
   and a 4-model soft-voting ensemble (Bagged HGB + ExtraTrees + RandomForest + LogisticRegression)
4. Fixes the alert cutoff by evaluating out-of-fold predictions on ALL training fires (including
   rows with missing wind/gusts) with a small safety margin (target 65% past recall -> >=60% future recall)

Run:
    python src/experiment_simpler_improved.py DETECTION_DATA.csv IGNITION_COVER.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from modelatge import llindar_recall_minim

RECENT_COLS = ["live_temp", "live_humidity", "live_wind", "live_gust"]


def add_leak_free_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute physical fire-weather, day-over-day jump, and hour features strictly before detection."""
    es = 0.6108 * np.exp(17.27 * df["live_temp"] / (df["live_temp"] + 237.3))
    vpd = es * np.clip(1.0 - df["live_humidity"] / 100.0, 0.0, 1.0)
    det_dt = pd.to_datetime(df["deteccion"], errors="coerce")
    extra = pd.DataFrame(
        {
            "live_vpd": vpd,
            "live_spread_idx": vpd * (1.0 + df["live_wind"]),
            "live_gust_spread_idx": vpd * (1.0 + df["live_gust"]),
            "live_gust_ratio": df["live_gust"] / (df["live_wind"] + 0.5),
            "temp_vs_prev": df["live_temp"] - df["previous_temp_max"],
            "hr_vs_prev": df["live_humidity"] - df["previous_hr_min"],
            "det_hour": det_dt.dt.hour + det_dt.dt.minute / 60.0,
        },
        index=df.index,
    )
    return pd.concat([df, extra], axis=1)


def make_hgb(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        class_weight=None,
        max_iter=300,
        learning_rate=0.02,
        max_depth=4,
        min_samples_leaf=60,
        l2_regularization=20.0,
        max_features=0.5,
        random_state=seed,
    )


def make_bagged_hgb() -> Pipeline:
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            (
                "clf",
                VotingClassifier(
                    estimators=[(f"hgb_{s}", make_hgb(s)) for s in (42, 43, 44, 45, 46)],
                    voting="soft",
                ),
            ),
        ]
    )


def make_clean_ensemble() -> VotingClassifier:
    return VotingClassifier(
        estimators=[
            ("hgb", make_bagged_hgb()),
            (
                "et",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        (
                            "clf",
                            ExtraTreesClassifier(
                                n_estimators=600,
                                min_samples_leaf=10,
                                max_features="sqrt",
                                class_weight=None,
                                n_jobs=-1,
                                random_state=42,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "rf",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        (
                            "clf",
                            RandomForestClassifier(
                                n_estimators=600,
                                min_samples_leaf=15,
                                max_features="sqrt",
                                class_weight=None,
                                n_jobs=-1,
                                random_state=42,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "lr",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("sc", StandardScaler()),
                        ("clf", LogisticRegression(alpha=10.0, max_iter=1000)),
                    ]
                ),
            ),
        ],
        voting="soft",
        weights=[0.45, 0.25, 0.20, 0.10],
    )


def make_old_hgb() -> Pipeline:
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            (
                "clf",
                HistGradientBoostingClassifier(
                    class_weight="balanced",
                    max_iter=300,
                    learning_rate=0.02,
                    max_depth=2,
                    random_state=42,
                ),
            ),
        ]
    )


def honest_oof_probs(model, tr_all: pd.DataFrame, cols: list[str], complete_train: bool) -> np.ndarray:
    """Train each GroupKFold split (optionally on complete weather) and score ALL val-fold rows."""
    oof = np.zeros(len(tr_all), dtype=float)
    gkf = GroupKFold(n_splits=5)
    for tr_idx, va_idx in gkf.split(tr_all, tr_all["incendi_gran"], groups=tr_all["any"]):
        fold_tr = tr_all.iloc[tr_idx]
        if complete_train:
            fold_tr = fold_tr.dropna(subset=RECENT_COLS)
        fold_va = tr_all.iloc[va_idx]
        m = clone(model)
        m.fit(fold_tr[cols], fold_tr["incendi_gran"])
        oof[va_idx] = m.predict_proba(fold_va[cols])[:, 1]
    return oof


def paired_bootstrap(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = 4000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if y[idx].sum() == 0:
            diffs[i] = np.nan
        else:
            diffs[i] = average_precision_score(y[idx], p_a[idx]) - average_precision_score(y[idx], p_b[idx])
    diffs = diffs[~np.isnan(diffs)]
    obs = average_precision_score(y, p_a) - average_precision_score(y, p_b)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(obs), float(lo), float(hi), float(np.mean(diffs > 0))


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python src/experiment_simpler_improved.py DETECTION_DATA.csv IGNITION_COVER.csv")
        sys.exit(1)

    df = pd.read_csv(sys.argv[1])
    cov = pd.read_csv(sys.argv[2])
    df = df.merge(cov, on="id_incendi", how="left")

    cover_cols = [
        "local_dense_forest",
        "local_open_forest",
        "local_shrub",
        "local_grass",
        "local_agriculture",
        "local_urban",
    ]
    bad_cov = df["cover_pixels"].isna() | (df["cover_pixels"] < 100)
    df.loc[bad_cov, cover_cols] = np.nan
    df = add_leak_free_features(df)

    place_old = [
        "weather_distance",
        "dia_any_sin",
        "dia_any_cos",
        "cap_de_setmana",
        "incendis_comarca_7d",
        "altitud_municipi",
        "log_densitat",
        "lat",
        "lon",
    ]
    place_clean_latlon = [
        "dia_any_sin",
        "dia_any_cos",
        "incendis_comarca_7d",
        "altitud_municipi",
        "log_densitat",
        "lat",
        "lon",
    ]
    place_clean_xy = [
        "dia_any_sin",
        "dia_any_cos",
        "incendis_comarca_7d",
        "altitud_municipi",
        "log_densitat",
        "x",
        "y",
    ]
    phys_feats = ["live_vpd", "live_spread_idx", "live_gust_spread_idx", "live_gust_ratio"]
    jump_feats = ["temp_vs_prev", "hr_vs_prev"]
    rain = [
        "station_history_pluja_7d",
        "station_history_pluja_30d",
        "station_history_pluja_90d",
        "station_history_dies_sense_pluja",
    ]
    prev_w = [
        "previous_temp_max",
        "previous_hr_min",
        "previous_vent_mitja",
        "previous_ratxa_max",
        "previous_precipitacio",
        "station_history_balanc_hidric_30d",
    ]

    # (cols, complete_train, model, oof_recall_target)
    candidates = {
        "0_full_det_all": (prev_w[:5] + rain + prev_w[5:] + place_old + RECENT_COLS, False, make_old_hgb(), 0.60),
        "1_simpler_prev": (RECENT_COLS + place_old, True, make_old_hgb(), 0.60),
        "2_nocover_improved": (RECENT_COLS + place_clean_latlon + phys_feats + jump_feats, True, make_bagged_hgb(), 0.65),
        "3_cover_improved_ens": (
            RECENT_COLS + place_clean_xy + phys_feats + cover_cols + jump_feats + ["det_hour"],
            True,
            make_clean_ensemble(),
            0.65,
        ),
    }

    rows = []
    all_preds = {}
    ys_by_year = {y: df.loc[df["any"] == y, "incendi_gran"].values for y in range(2017, 2023)}

    for name, (cols, complete, model, rec_target) in candidates.items():
        all_preds[name] = {}
        for year in range(2017, 2023):
            tr_all = df[df["any"] < year]
            te = df[df["any"] == year]
            oof = honest_oof_probs(model, tr_all, cols, complete_train=complete)
            thr = llindar_recall_minim(tr_all["incendi_gran"].values, oof, recall_minim=rec_target)

            tr_fit = tr_all.dropna(subset=RECENT_COLS) if complete else tr_all
            m = clone(model)
            m.fit(tr_fit[cols], tr_fit["incendi_gran"])
            p = m.predict_proba(te[cols])[:, 1]
            y = te["incendi_gran"].values
            all_preds[name][year] = p
            rows.append(
                {
                    "candidate": name,
                    "year": year,
                    "fires": len(y),
                    "large_fires": int(y.sum()),
                    "average_precision": average_precision_score(y, p),
                    "roc_auc": roc_auc_score(y, p),
                    "brier": brier_score_loss(y, p),
                    "recall": recall_score(y, p >= thr),
                    "precision": precision_score(y, p >= thr, zero_division=0),
                    "caught": int(np.sum((p >= thr) & (y == 1))),
                    "alerts": int(np.sum(p >= thr)),
                    "threshold": thr,
                }
            )

    res = pd.DataFrame(rows)
    out_dir = Path(__file__).resolve().parents[1] / "models"
    out_csv = out_dir / "experiment_simpler_improved.csv"
    res.to_csv(out_csv, index=False)

    print("=== SUMMARY: 2017-2021 (1,857 fires, 223 large) ===")
    for name in candidates:
        sub = res[(res["candidate"] == name) & (res["year"] < 2022)]
        y_all = np.concatenate([ys_by_year[y] for y in range(2017, 2022)])
        p_all = np.concatenate([all_preds[name][y] for y in range(2017, 2022)])
        c, a = int(sub["caught"].sum()), int(sub["alerts"].sum())
        print(
            f"{name:22s} | MeanAP={sub['average_precision'].mean():.4f} | PoolAP={average_precision_score(y_all, p_all):.4f} "
            f"| ROC={roc_auc_score(y_all, p_all):.4f} | Brier={brier_score_loss(y_all, p_all):.4f} "
            f"| Caught={c:3d}/223 ({c/223*100:4.1f}%) | Alerts={a:3d} | Prec={c/a*100:4.1f}%"
        )

    print("\n=== SUMMARY: 2022 (605 fires, 72 large) ===")
    for name in candidates:
        r = res[(res["candidate"] == name) & (res["year"] == 2022)].iloc[0]
        print(
            f"{name:22s} | AP={r['average_precision']:.4f} | ROC={r['roc_auc']:.4f} | Brier={r['brier']:.4f} "
            f"| Caught={int(r['caught']):2d}/72 ({r['recall']*100:4.1f}%) | Alerts={int(r['alerts']):3d} | Prec={r['precision']*100:4.1f}%"
        )

    y_17_21 = np.concatenate([ys_by_year[y] for y in range(2017, 2022)])
    boot_rows = []
    pairs = [
        ("2_nocover_improved", "1_simpler_prev"),
        ("3_cover_improved_ens", "1_simpler_prev"),
        ("3_cover_improved_ens", "0_full_det_all"),
        ("2_nocover_improved", "0_full_det_all"),
    ]
    print("\n=== PAIRED BOOTSTRAP (4,000 resamples) ===")
    for period, y_vec, getter in [
        ("2017-2021", y_17_21, lambda nm: np.concatenate([all_preds[nm][yr] for yr in range(2017, 2022)])),
        ("2022", ys_by_year[2022], lambda nm: all_preds[nm][2022]),
    ]:
        for a, b in pairs:
            obs, lo, hi, pct = paired_bootstrap(y_vec, getter(a), getter(b))
            boot_rows.append(
                {
                    "period": period,
                    "model_a": a,
                    "model_b": b,
                    "diff_ap": obs,
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "prob_a_gt_b": pct,
                }
            )
            print(f"  [{period:9s}] {a:20s} vs {b:15s}: {obs:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  win={pct*100:5.1f}%")

    boot_csv = out_dir / "paired_simpler_improved.csv"
    pd.DataFrame(boot_rows).to_csv(boot_csv, index=False)
    print("\nSaved:", out_csv)
    print("Saved:", boot_csv)


if __name__ == "__main__":
    main()
