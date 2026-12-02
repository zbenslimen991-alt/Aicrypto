"""Chronological discovery of robust two-feature interactions from closed signals."""
import math
import numpy as np


def _clean_rows(samples, feature_count):
    rows = []
    seen = set()
    for row in samples or []:
        if not isinstance(row, dict):
            continue
        sid = row.get("signal_id")
        if sid and sid in seen:
            continue
        try:
            x = np.asarray(row["x"], dtype=np.float64).reshape(-1)
            ret = float(row["net_return"])
            entry_ts = int(row["entry_ts"])
            closed_ts = int(row["closed_ts"])
            if (len(x) != feature_count or not np.isfinite(x).all()
                    or not math.isfinite(ret) or entry_ts <= 0 or closed_ts < entry_ts):
                continue
            if sid:
                seen.add(sid)
            rows.append({"x": x, "ret": ret, "entry_ts": entry_ts,
                         "closed_ts": closed_ts, "signal_id": str(sid or "")})
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    rows.sort(key=lambda r: (r["entry_ts"], r["closed_ts"], r["signal_id"]))
    return rows


def _metrics(values):
    a = np.asarray(values, dtype=np.float64)
    if not len(a):
        return {"samples": 0, "win_rate": None, "average_return": None,
                "profit_factor": None, "mean_ci_low": None, "mean_ci_high": None}
    gains = float(a[a > 0].sum())
    losses = float(-a[a < 0].sum())
    mean = float(a.mean())
    se = float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else None
    return {
        "samples": int(len(a)),
        "win_rate": float((a > 0).mean()),
        "average_return": mean,
        "profit_factor": (gains / losses if losses > 0 else (999.0 if gains > 0 else 0.0)),
        "mean_ci_low": mean - 1.96 * se if se is not None else None,
        "mean_ci_high": mean + 1.96 * se if se is not None else None,
    }


def discover_feature_interactions(samples, feature_names, max_features=18,
                                  min_total_samples=120, min_train=20,
                                  min_validation=8, min_test=12, max_patterns=12):
    """Discover pairwise bins on oldest data, rank on middle data, report on newest data.

    Features and thresholds are selected without looking at the final test partition.
    A signal is counted once by signal_id. Samples with overlapping outcome horizons
    across split boundaries are purged using entry_ts/closed_ts.
    """
    names = list(feature_names or [])
    rows = _clean_rows(samples, len(names))
    empty = {"version": 1, "status": "insufficient_history", "samples": len(rows),
             "features_examined": 0, "candidate_patterns": 0, "validated_patterns": [],
             "winning_patterns": [], "loss_patterns": [], "validation": "chronological_60_20_20_purged"}
    if len(rows) < min_total_samples or len(names) < 2:
        return empty

    n = len(rows)
    cut1, cut2 = int(n * .60), int(n * .80)
    if cut1 < min_train or cut2 - cut1 < min_validation or n - cut2 < min_test:
        return empty
    boundary1 = rows[cut1]["entry_ts"]
    boundary2 = rows[cut2]["entry_ts"]
    train = [r for r in rows[:cut1] if r["closed_ts"] < boundary1]
    validation = [r for r in rows[cut1:cut2] if r["closed_ts"] < boundary2]
    test = rows[cut2:]
    if len(train) < min_train or len(validation) < min_validation or len(test) < min_test:
        empty["status"] = "insufficient_non_overlapping_history"
        empty["train_samples"] = len(train)
        empty["validation_samples"] = len(validation)
        empty["test_samples"] = len(test)
        return empty

    X_train = np.stack([r["x"] for r in train])
    y_train = np.asarray([r["ret"] for r in train], dtype=np.float64)
    X_val = np.stack([r["x"] for r in validation])
    y_val = np.asarray([r["ret"] for r in validation], dtype=np.float64)
    X_test = np.stack([r["x"] for r in test])
    y_test = np.asarray([r["ret"] for r in test], dtype=np.float64)

    # Rank features using only the oldest training partition.
    scores = []
    for j in range(X_train.shape[1]):
        col = X_train[:, j]
        if float(np.std(col)) < 1e-10:
            continue
        corr = np.corrcoef(col, y_train)[0, 1]
        if np.isfinite(corr):
            scores.append((abs(float(corr)), j))
    scores.sort(reverse=True)
    selected = [j for _, j in scores[:max(2, min(int(max_features), len(scores)))]]
    if len(selected) < 2:
        empty["status"] = "insufficient_feature_variation"
        return empty

    candidates = []
    baseline_val = float(y_val.mean())
    for ai, left in enumerate(selected):
        ql = np.quantile(X_train[:, left], [1/3, 2/3])
        if ql[0] >= ql[1]:
            continue
        tr_l = np.digitize(X_train[:, left], ql)
        va_l = np.digitize(X_val[:, left], ql)
        te_l = np.digitize(X_test[:, left], ql)
        for right in selected[ai + 1:]:
            qr = np.quantile(X_train[:, right], [1/3, 2/3])
            if qr[0] >= qr[1]:
                continue
            tr_r = np.digitize(X_train[:, right], qr)
            va_r = np.digitize(X_val[:, right], qr)
            te_r = np.digitize(X_test[:, right], qr)
            for a in range(3):
                for b in range(3):
                    tr_mask = (tr_l == a) & (tr_r == b)
                    va_mask = (va_l == a) & (va_r == b)
                    tr_n, va_n = int(tr_mask.sum()), int(va_mask.sum())
                    if tr_n < min_train or va_n < min_validation:
                        continue
                    train_mean = float(y_train[tr_mask].mean())
                    val_values = y_val[va_mask]
                    val_mean = float(val_values.mean())
                    # The middle partition ranks candidates; the newest partition
                    # remains untouched until the shortlist has been selected.
                    effect = abs(val_mean - baseline_val)
                    confidence = effect * math.sqrt(va_n) / (float(val_values.std()) + 1e-9)
                    candidates.append({
                        "left": left, "right": right, "left_bin": a, "right_bin": b,
                        "train_samples": tr_n, "validation_samples": va_n,
                        "train_average_return": train_mean,
                        "validation_average_return": val_mean,
                        "validation_win_rate": float((val_values > 0).mean()),
                        "validation_effect": val_mean - baseline_val,
                        "rank_score": float(confidence),
                    })
    candidates.sort(key=lambda p: p["rank_score"], reverse=True)
    shortlist = candidates[:max_patterns * 2]
    validated = []
    baseline_test = float(y_test.mean())
    for p in shortlist:
        left, right = p["left"], p["right"]
        ql = np.quantile(X_train[:, left], [1/3, 2/3])
        qr = np.quantile(X_train[:, right], [1/3, 2/3])
        mask = ((np.digitize(X_test[:, left], ql) == p["left_bin"])
                & (np.digitize(X_test[:, right], qr) == p["right_bin"]))
        values = y_test[mask]
        if len(values) < min_test:
            continue
        m = _metrics(values)
        test_effect = float(m["average_return"] - baseline_test)
        val_effect = float(p["validation_effect"])
        same_direction = (val_effect > 0 and test_effect > 0) or (val_effect < 0 and test_effect < 0)
        if not same_direction:
            continue
        kind = "winning" if m["average_return"] > 0 and test_effect > 0 else (
            "loss_risk" if m["average_return"] < 0 and test_effect < 0 else "mixed")
        if kind == "mixed":
            continue
        validated.append({
            "type": kind,
            "condition": [
                {"feature": names[left], "bin": ["low", "medium", "high"][p["left_bin"]]},
                {"feature": names[right], "bin": ["low", "medium", "high"][p["right_bin"]]},
            ],
            "train_samples": p["train_samples"],
            "validation_samples": p["validation_samples"],
            "validation_average_return": p["validation_average_return"],
            "test_effect_vs_baseline": test_effect,
            "feature_thresholds": {"left": ql.astype(float).tolist(),
                                   "right": qr.astype(float).tolist()},
            **m,
            "status": "validated_out_of_sample",
        })
    validated.sort(key=lambda p: (p["type"] != "winning",
                                  -(p["average_return"] if p["type"] == "winning"
                                    else -p["average_return"])))
    winning = [p for p in validated if p["type"] == "winning"][:max_patterns]
    losing = [p for p in validated if p["type"] == "loss_risk"][:max_patterns]
    return {
        "version": 1,
        "status": "validated" if validated else "no_robust_patterns_yet",
        "samples": n,
        "train_samples": len(train),
        "validation_samples": len(validation),
        "test_samples": len(test),
        "features_examined": len(selected),
        "candidate_patterns": len(candidates),
        "validated_patterns": validated[:max_patterns * 2],
        "winning_patterns": winning,
        "loss_patterns": losing,
        "test_baseline": _metrics(y_test),
        "validation": "chronological_60_20_20_purged",
        "note": "Patterns are analytical explanations only; they do not block signal generation."
    }
