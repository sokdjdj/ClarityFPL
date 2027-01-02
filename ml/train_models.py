"""
Regularized scikit-learn HistGradientBoosting trainer + JSON exporter for ClarityFPL v6.
  - Zero libomp dependency (LightGBM-style histogram leaf-wise GBDT).
  - GW-grouped early-stopping (holds out final ~20% of GWs within training set to pick best_iter,
    then refits on 100% of training rows with fixed max_iter=best_iter — zero random row leakage).
  - Strict out-of-season evaluation (2024/25 trained on 2023/24 only; 2025/26 on 2023/24 + 2024/25).
  - Paired GW-clustered 95% bootstrap CIs (Rule 3).
  - Python/TS JSON parity assertion < 1e-4.

Usage:
  .venv/bin/python ml/train_models.py --feature-set setA --dataset-suffix -v6 --out-tag setA --minutes-only
  .venv/bin/python ml/train_models.py --feature-set setB --dataset-suffix -v6 --out-tag setB --minutes-only
  .venv/bin/python ml/train_models.py --dataset-suffix -v6-res --out-tag v6 --residuals-only
"""
import argparse
import json
import math
import os
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import log_loss, mean_squared_error

CACHE_DIR = os.path.join(os.getcwd(), ".cache")

SET_A_LEN = 35  # 28 base + 7 availability/returning features
SET_B_EXTRA = ["selectedByPercent", "netTransfersPerOwner", "transfersOutPerOwner", "penaltiesOrder", "currentPrice"]


def export_hgb_to_json(model, feature_names, task: str, version: str):
    baseline = float(np.ravel(model._baseline_prediction)[0])
    trees = []
    for pred_arr in model._predictors:
        pred = pred_arr[0]
        nodes = []
        for nd in pred.nodes:
            is_leaf = bool(nd["is_leaf"])
            nodes.append({
                "isLeaf": is_leaf,
                "value": round(float(nd["value"]), 6) if is_leaf else 0.0,
                "featureIdx": int(nd["feature_idx"]),
                "threshold": round(float(nd["num_threshold"]), 6) if not is_leaf else 0.0,
                "left": int(nd["left"]) if not is_leaf else -1,
                "right": int(nd["right"]) if not is_leaf else -1,
                "missingLeft": bool(nd["missing_go_to_left"]),
            })
        trees.append({"nodes": nodes})
    return {
        "version": version,
        "task": task,
        "featureNames": list(feature_names),
        "baselinePrediction": round(baseline, 6),
        "trees": trees,
    }


def predict_json_raw(model_json, X: np.ndarray) -> np.ndarray:
    out = np.full(X.shape[0], model_json["baselinePrediction"], dtype=np.float64)
    for tree in model_json["trees"]:
        nodes = tree["nodes"]
        for i in range(X.shape[0]):
            idx = 0
            while True:
                n = nodes[idx]
                if n["isLeaf"]:
                    out[i] += n["value"]
                    break
                x = X[i, n["featureIdx"]]
                go_left = n["missingLeft"] if math.isnan(x) else (x <= n["threshold"])
                idx = n["left"] if go_left else n["right"]
    return out


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def paired_gw_bootstrap_rmse_ci(gws, err_a_sq, err_b_sq, iters=1000, seed=42):
    rng = np.random.default_rng(seed)
    uniq = np.unique(gws)
    sum_a = np.array([err_a_sq[gws == g].sum() for g in uniq])
    sum_b = np.array([err_b_sq[gws == g].sum() for g in uniq])
    cnt = np.array([(gws == g).sum() for g in uniq])
    G = len(uniq)
    diffs = np.empty(iters)
    for i in range(iters):
        idx = rng.integers(0, G, size=G)
        ra = math.sqrt(sum_a[idx].sum() / cnt[idx].sum())
        rb = math.sqrt(sum_b[idx].sum() / cnt[idx].sum())
        diffs[i] = ra - rb
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def paired_gw_bootstrap_mean_ci(gws, loss_a, loss_b, iters=1000, seed=42):
    rng = np.random.default_rng(seed)
    uniq = np.unique(gws)
    diff_sum = np.array([(loss_a[gws == g] - loss_b[gws == g]).sum() for g in uniq])
    cnt = np.array([(gws == g).sum() for g in uniq])
    G = len(uniq)
    diffs = np.empty(iters)
    for i in range(iters):
        idx = rng.integers(0, G, size=G)
        diffs[i] = diff_sum[idx].sum() / cnt[idx].sum()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return round(float(lo), 5), round(float(hi), 5)


def load_dataset(filename: str):
    with open(os.path.join(CACHE_DIR, filename), "r") as f:
        return json.load(f)


def gw_grouped_val_mask(seasons: np.ndarray, gws: np.ndarray, val_frac: float = 0.2) -> np.ndarray:
    """Marks the final `val_frac` of GWs in each training season as validation (zero random row leakage)."""
    mask = np.zeros(len(gws), dtype=bool)
    for s in np.unique(seasons):
        s_idx = np.where(seasons == s)[0]
        uniq_gw = np.sort(np.unique(gws[s_idx]))
        n_val = max(2, int(round(len(uniq_gw) * val_frac)))
        val_gws = set(uniq_gw[-n_val:].tolist())
        for i in s_idx:
            if int(gws[i]) in val_gws:
                mask[i] = True
    return mask


def fit_clf_gw_grouped(X: np.ndarray, y: np.ndarray, seasons: np.ndarray, gws: np.ndarray):
    val_mask = gw_grouped_val_mask(seasons, gws, val_frac=0.2)
    tr_mask = ~val_mask
    probe = HistGradientBoostingClassifier(
        max_leaf_nodes=15, max_depth=4, min_samples_leaf=80,
        l2_regularization=5.0, learning_rate=0.04, max_iter=240,
        early_stopping=False, random_state=42,
    )
    probe.fit(X[tr_mask], y[tr_mask])
    best_iter = 100
    best_loss = float("inf")
    for k, stage_probs in enumerate(probe.staged_predict_proba(X[val_mask]), start=1):
        if k < 20 or (k % 5 != 0 and k != 240):
            continue
        loss = float(log_loss(y[val_mask], np.clip(stage_probs[:, 1], 1e-6, 1 - 1e-6)))
        if loss < best_loss:
            best_loss = loss
            best_iter = k
    clf = HistGradientBoostingClassifier(
        max_leaf_nodes=15, max_depth=4, min_samples_leaf=80,
        l2_regularization=5.0, learning_rate=0.04, max_iter=best_iter,
        early_stopping=False, random_state=42,
    )
    clf.fit(X, y)
    return clf, best_iter


def fit_reg_gw_grouped(X: np.ndarray, y: np.ndarray, seasons: np.ndarray, gws: np.ndarray):
    val_mask = gw_grouped_val_mask(seasons, gws, val_frac=0.2)
    tr_mask = ~val_mask
    probe = HistGradientBoostingRegressor(
        max_leaf_nodes=12, max_depth=3, min_samples_leaf=120,
        l2_regularization=15.0, learning_rate=0.03, max_iter=200,
        early_stopping=False, random_state=42,
    )
    probe.fit(X[tr_mask], y[tr_mask])
    best_iter = 60
    best_mse = float("inf")
    for k, stage_pred in enumerate(probe.staged_predict(X[val_mask]), start=1):
        if k < 15 or (k % 5 != 0 and k != 200):
            continue
        mse = float(mean_squared_error(y[val_mask], stage_pred))
        if mse < best_mse:
            best_mse = mse
            best_iter = k
    reg = HistGradientBoostingRegressor(
        max_leaf_nodes=12, max_depth=3, min_samples_leaf=120,
        l2_regularization=15.0, learning_rate=0.03, max_iter=best_iter,
        early_stopping=False, random_state=42,
    )
    reg.fit(X, y)
    return reg, best_iter


def select_feature_indices(all_names, feature_set: str):
    if feature_set == "base":
        return list(range(28)), all_names[:28]
    if feature_set == "setA":
        return list(range(SET_A_LEN)), all_names[:SET_A_LEN]
    if feature_set == "setB":
        return list(range(len(all_names))), list(all_names)
    raise ValueError(f"Unknown feature set: {feature_set}")


def train_and_eval_minutes(dataset_suffix: str, feature_set: str, out_tag: str, write_prod: bool):
    d23 = load_dataset(f"ml-dataset-2324{dataset_suffix}.json")
    d24 = load_dataset(f"ml-dataset-2425{dataset_suffix}.json")
    d25 = load_dataset(f"ml-dataset-2526{dataset_suffix}.json")
    all_names = d23["minutesFeatures"]
    f_idx, feat_names = select_feature_indices(all_names, feature_set)

    def to_xy(ds, target_key, season_code: int):
        rows = ds["rows"]
        X = np.array([[r["minutesX"][j] for j in f_idx] for r in rows], dtype=np.float64)
        y = np.array([r[target_key] for r in rows], dtype=np.int32)
        gws = np.array([r["gw"] for r in rows], dtype=np.int32)
        seas = np.full(len(rows), season_code, dtype=np.int32)
        lp_key = {"started": "logPStart", "played60": "logP60", "played": "logPPlay"}[target_key]
        log_p = np.array([r[lp_key] for r in rows], dtype=np.float64)
        playable = np.array([r.get("isPlayable", 1) for r in rows], dtype=np.int32) == 1
        return X, y, seas, gws, log_p, playable

    print(f"=== TASK 2 HIST-GBDT MINUTES ({feature_set}, {len(feat_names)} feats, ds={dataset_suffix}, GW-grouped early stop) ===")
    verdicts = {}
    eval_24_bundle = {}
    eval_25_bundle = {}

    for target in ["started", "played60", "played"]:
        X23, y23, s23, gw23, _, _ = to_xy(d23, target, 23)
        X24, y24, s24, gw24, lp24, pl24 = to_xy(d24, target, 24)
        X25, y25, s25, gw25, lp25, pl25 = to_xy(d25, target, 25)

        m24, it24 = fit_clf_gw_grouped(X23, y23, s23, gw23)
        j24 = export_hgb_to_json(m24, feat_names, "binary", f"hgb-min-{target}-{out_tag}-eval2425")
        p24_py = m24.predict_proba(X24)[:, 1]
        p24_js = sigmoid(predict_json_raw(j24, X24[:200]))
        parity_err = float(np.max(np.abs(p24_py[:200] - p24_js)))
        assert parity_err < 1e-4, f"JSON export parity mismatch: {parity_err}"

        m25, it25 = fit_clf_gw_grouped(
            np.vstack([X23, X24]), np.concatenate([y23, y24]),
            np.concatenate([s23, s24]), np.concatenate([gw23, gw24]),
        )
        j25 = export_hgb_to_json(m25, feat_names, "binary", f"hgb-min-{target}-{out_tag}-eval2526")
        p25_py = m25.predict_proba(X25)[:, 1]

        print(f"\nTarget: {target} (it24={it24}, it25={it25}, parity={parity_err:.2e})")
        best_alpha = 0.0
        best_b24 = float(np.mean((lp24 - y24) ** 2))
        for alpha in [0.5, 0.75, 1.0]:
            b24 = (1 - alpha) * lp24 + alpha * p24_py
            b25 = (1 - alpha) * lp25 + alpha * p25_py
            bs24 = float(np.mean((b24 - y24) ** 2))
            bs25 = float(np.mean((b25 - y25) ** 2))
            bs24_p = float(np.mean((b24[pl24] - y24[pl24]) ** 2))
            bs25_p = float(np.mean((b25[pl25] - y25[pl25]) ** 2))
            ci24 = paired_gw_bootstrap_mean_ci(gw24, (b24 - y24) ** 2, (lp24 - y24) ** 2)
            ci25 = paired_gw_bootstrap_mean_ci(gw25, (b25 - y25) ** 2, (lp25 - y25) ** 2)
            print(f"  alpha={alpha:.2f} | 24/25 Brier={bs24:.5f} (pl={bs24_p:.5f}) CI={ci24} | 25/26 Brier={bs25:.5f} (pl={bs25_p:.5f}) CI={ci25}")
            if ci24[1] < 0 and bs24 < best_b24:
                best_b24 = bs24
                best_alpha = alpha

        keep = False
        if best_alpha > 0:
            b25_sel = (1 - best_alpha) * lp25 + best_alpha * p25_py
            ci25_sel = paired_gw_bootstrap_mean_ci(gw25, (b25_sel - y25) ** 2, (lp25 - y25) ** 2)
            keep = ci25_sel[1] < 0
        verdicts[target] = {"alpha": best_alpha if keep else 0.0, "keep": keep, "it24": it24, "it25": it25}
        print(f"  -> Verdict ({target}): {'KEEP' if keep else 'REVERT'} (alpha={verdicts[target]['alpha']})")
        if keep:
            eval_24_bundle[target] = {"alpha": best_alpha, "model": j24}
            eval_25_bundle[target] = {"alpha": best_alpha, "model": j25}

    with open(os.path.join(CACHE_DIR, f"ml-minutes-{out_tag}-verdicts.json"), "w") as f:
        json.dump(verdicts, f, indent=2)
    with open(os.path.join(CACHE_DIR, f"ml-minutes-{out_tag}-eval2425.json"), "w") as f:
        json.dump(eval_24_bundle, f)
    with open(os.path.join(CACHE_DIR, f"ml-minutes-{out_tag}-eval2526.json"), "w") as f:
        json.dump(eval_25_bundle, f)

    if write_prod and any(v["keep"] for v in verdicts.values()):
        prod_models = {}
        for target, v in verdicts.items():
            if not v["keep"]:
                continue
            X23, y23, s23, gw23, _, _ = to_xy(d23, target, 23)
            X24, y24, s24, gw24, _, _ = to_xy(d24, target, 24)
            X25, y25, s25, gw25, _, _ = to_xy(d25, target, 25)
            clf, it_prod = fit_clf_gw_grouped(
                np.vstack([X23, X24, X25]), np.concatenate([y23, y24, y25]),
                np.concatenate([s23, s24, s25]), np.concatenate([gw23, gw24, gw25]),
            )
            prod_models[target] = {
                "alpha": v["alpha"],
                "model": export_hgb_to_json(clf, feat_names, "binary", f"hgb-min-{target}-{out_tag}-v6"),
            }
            print(f"  production {target}: best_iter={it_prod}")
        out_dir = os.path.join(os.getcwd(), "server", "models")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "gbdt-minutes.json"), "w") as f:
            json.dump(prod_models, f)
        print(f"Saved production minutes model ({out_tag}, {len(feat_names)} feats) -> server/models/gbdt-minutes.json")


def train_and_eval_residuals(dataset_suffix: str, out_tag: str, write_prod: bool):
    d23 = load_dataset(f"ml-dataset-2324{dataset_suffix}.json")
    d24 = load_dataset(f"ml-dataset-2425{dataset_suffix}.json")
    d25 = load_dataset(f"ml-dataset-2526{dataset_suffix}.json")
    feat_names = d23["residualFeatures"]
    val_idx = feat_names.index("laggedValue")
    nfx_idx = feat_names.index("nFx")

    print(f"\n=== TASK 2 HIST-GBDT RESIDUAL STACKERS (ds={dataset_suffix}, GW-grouped early stop) ===")
    verdicts = {}
    prod_models = {}
    eval_24_res = {}
    eval_25_res = {}
    for pos in ["GKP", "DEF", "MID", "FWD"]:
        def filter_pos(ds, season_code: int):
            sub = [r for r in ds["rows"] if r["position"] == pos]
            X = np.array([r["residualX"] for r in sub], dtype=np.float64)
            y_act = np.array([r["actualPoints"] for r in sub], dtype=np.float64)
            y_phy = np.array([r["yPhysics"] for r in sub], dtype=np.float64)
            gws = np.array([r["gw"] for r in sub], dtype=np.int32)
            seas = np.full(len(sub), season_code, dtype=np.int32)
            return X, y_act, y_phy, y_act - y_phy, seas, gws

        X23, ya23, yp23, res23, s23, gw23 = filter_pos(d23, 23)
        X24, ya24, yp24, res24, s24, gw24 = filter_pos(d24, 24)
        X25, ya25, yp25, res25, s25, gw25 = filter_pos(d25, 25)

        m24, it24 = fit_reg_gw_grouped(X23, res23, s23, gw23)
        j24 = export_hgb_to_json(m24, feat_names, "regression", f"hgb-res-{pos}-{out_tag}-eval2425")
        pr24_py = m24.predict(X24)
        pr24_js = predict_json_raw(j24, X24[:200])
        parity_err = float(np.max(np.abs(pr24_py[:200] - pr24_js)))
        assert parity_err < 1e-4, f"Residual JSON parity mismatch: {parity_err}"

        m25, it25 = fit_reg_gw_grouped(
            np.vstack([X23, X24]), np.concatenate([res23, res24]),
            np.concatenate([s23, s24]), np.concatenate([gw23, gw24]),
        )
        pr25_py = m25.predict(X25)

        rmse24_base = math.sqrt(float(np.mean((yp24 - ya24) ** 2)))
        rmse25_base = math.sqrt(float(np.mean((yp25 - ya25) ** 2)))
        print(f"\nPosition: {pos} (it24={it24}, it25={it25}, base24={rmse24_base:.4f}, base25={rmse25_base:.4f}, parity={parity_err:.2e})")

        best_w = 0.0
        best_r24 = rmse24_base
        for w in [0.25, 0.5, 0.75, 1.0]:
            p24 = np.clip(yp24 + w * pr24_py, 0.0, 25.0)
            p25 = np.clip(yp25 + w * pr25_py, 0.0, 25.0)
            r24 = math.sqrt(float(np.mean((p24 - ya24) ** 2)))
            r25 = math.sqrt(float(np.mean((p25 - ya25) ** 2)))
            ci24 = paired_gw_bootstrap_rmse_ci(gw24, (p24 - ya24) ** 2, (yp24 - ya24) ** 2)
            ci25 = paired_gw_bootstrap_rmse_ci(gw25, (p25 - ya25) ** 2, (yp25 - ya25) ** 2)
            prem24 = X24[:, val_idx] >= 7.0
            prem25 = X25[:, val_idx] >= 7.0
            dgw24 = X24[:, nfx_idx] >= 2
            dgw25 = X25[:, nfx_idx] >= 2
            pb24 = float(np.mean(p24[prem24] - ya24[prem24])) if prem24.any() else 0.0
            pb25 = float(np.mean(p25[prem25] - ya25[prem25])) if prem25.any() else 0.0
            db24 = float(np.mean(p24[dgw24] - ya24[dgw24])) if dgw24.any() else 0.0
            db25 = float(np.mean(p25[dgw25] - ya25[dgw25])) if dgw25.any() else 0.0
            print(f"  w={w:.2f} | 24/25 RMSE={r24:.4f} CI={ci24} prem={pb24:+.3f} dgw={db24:+.3f} | 25/26 RMSE={r25:.4f} CI={ci25} prem={pb25:+.3f} dgw={db25:+.3f}")
            if ci24[1] < 0 and r24 < best_r24:
                best_r24 = r24
                best_w = w

        keep = False
        if best_w > 0:
            p25_sel = np.clip(yp25 + best_w * pr25_py, 0.0, 25.0)
            ci25_sel = paired_gw_bootstrap_rmse_ci(gw25, (p25_sel - ya25) ** 2, (yp25 - ya25) ** 2)
            keep = ci25_sel[1] < 0
        verdicts[pos] = {"weight": best_w if keep else 0.0, "keep": keep, "it24": it24, "it25": it25}
        print(f"  -> Verdict ({pos}): {'KEEP' if keep else 'REVERT'} (weight={verdicts[pos]['weight']})")

        if keep:
            eval_24_res[pos] = {"weight": best_w, "model": j24}
            eval_25_res[pos] = {"weight": best_w, "model": export_hgb_to_json(m25, feat_names, "regression", f"hgb-res-{pos}-{out_tag}-eval2526")}
            if write_prod:
                reg_prod, it_prod = fit_reg_gw_grouped(
                    np.vstack([X23, X24, X25]), np.concatenate([res23, res24, res25]),
                    np.concatenate([s23, s24, s25]), np.concatenate([gw23, gw24, gw25]),
                )
                prod_models[pos] = {"weight": best_w, "model": export_hgb_to_json(reg_prod, feat_names, "regression", f"hgb-res-{pos}-{out_tag}-v6")}
                print(f"  production {pos}: best_iter={it_prod}")

    with open(os.path.join(CACHE_DIR, f"ml-residuals-{out_tag}-eval2425.json"), "w") as f:
        json.dump(eval_24_res, f)
    with open(os.path.join(CACHE_DIR, f"ml-residuals-{out_tag}-eval2526.json"), "w") as f:
        json.dump(eval_25_res, f)
    with open(os.path.join(CACHE_DIR, f"ml-residuals-{out_tag}-verdicts.json"), "w") as f:
        json.dump(verdicts, f, indent=2)
    if write_prod and prod_models:
        out_dir = os.path.join(os.getcwd(), "server", "models")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "gbdt-residuals.json"), "w") as f:
            json.dump(prod_models, f)
        print(f"Saved production residual models ({list(prod_models.keys())}) -> server/models/gbdt-residuals.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-set", default="setA", choices=["base", "setA", "setB"])
    ap.add_argument("--dataset-tag", default="", help="Dataset tag without leading dash, e.g. v6 or v6-48h")
    ap.add_argument("--dataset-suffix", default="", help="Legacy suffix including dash (e.g. --dataset-suffix=-v6)")
    ap.add_argument("--out-tag", default="setA")
    ap.add_argument("--minutes-only", action="store_true")
    ap.add_argument("--residuals-only", action="store_true")
    ap.add_argument("--write-prod", action="store_true")
    args = ap.parse_args()
    if args.dataset_tag:
        ds_suffix = args.dataset_tag if args.dataset_tag.startswith("-") else f"-{args.dataset_tag}"
    elif args.dataset_suffix:
        ds_suffix = args.dataset_suffix
    else:
        ds_suffix = "-v6"
    if not args.residuals_only:
        train_and_eval_minutes(ds_suffix, args.feature_set, args.out_tag, args.write_prod)
    if not args.minutes_only:
        train_and_eval_residuals(ds_suffix, args.out_tag, args.write_prod)
