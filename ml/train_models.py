"""
Shared exporter + trainer for regularized scikit-learn HistGradientBoosting models
(LightGBM-style histogram leaf-wise GBDT, zero libomp dependency).
Exports compact JSON consumed by server/gbdtInference.ts and rigorously evaluates
strict out-of-season performance with paired GW-clustered 95% bootstrap CIs (Rule 3).
"""
import json
import math
import os
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

CACHE_DIR = os.path.join(os.getcwd(), ".cache")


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


def train_and_eval_minutes():
    d23 = load_dataset("ml-dataset-2324.json")
    d24 = load_dataset("ml-dataset-2425.json")
    d25 = load_dataset("ml-dataset-2526.json")
    feat_names = d23["minutesFeatures"]

    def to_xy(ds, target_key):
        X = np.array([r["minutesX"] for r in ds["rows"]], dtype=np.float64)
        y = np.array([r[target_key] for r in ds["rows"]], dtype=np.int32)
        gws = np.array([r["gw"] for r in ds["rows"]], dtype=np.int32)
        log_p = np.array([r[{"started": "logPStart", "played60": "logP60", "played": "logPPlay"}[target_key]] for r in ds["rows"]], dtype=np.float64)
        return X, y, gws, log_p

    print("=== PHASE 2.4: DEDICATED HIST-GBDT MINUTES MODEL (STRICT OUT-OF-SEASON) ===")
    verdicts = {}
    eval_24_bundle = {}
    eval_25_bundle = {}
    for target in ["started", "played60", "played"]:
        X23, y23, _, _ = to_xy(d23, target)
        X24, y24, gw24, lp24 = to_xy(d24, target)
        X25, y25, gw25, lp25 = to_xy(d25, target)

        def fit_clf(Xtr, ytr):
            clf = HistGradientBoostingClassifier(
                max_leaf_nodes=15, max_depth=4, min_samples_leaf=80,
                l2_regularization=5.0, learning_rate=0.04, max_iter=150,
                early_stopping=True, validation_fraction=0.15, random_state=42,
            )
            clf.fit(Xtr, ytr)
            return clf

        # Out-of-season 2024/25 (trained on 2023/24 ONLY)
        m24 = fit_clf(X23, y23)
        j24 = export_hgb_to_json(m24, feat_names, "binary", f"hgb-min-{target}-eval2425")
        p24_py = m24.predict_proba(X24)[:, 1]
        p24_js = sigmoid(predict_json_raw(j24, X24[:200]))
        parity_err = float(np.max(np.abs(p24_py[:200] - p24_js)))
        assert parity_err < 1e-4, f"JSON export parity mismatch: {parity_err}"

        # Out-of-season 2025/26 (trained on 2023/24 + 2024/25 ONLY)
        m25 = fit_clf(np.vstack([X23, X24]), np.concatenate([y23, y24]))
        j25 = export_hgb_to_json(m25, feat_names, "binary", f"hgb-min-{target}-eval2526")
        p25_py = m25.predict_proba(X25)[:, 1]

        best_alpha = 0.0
        best_b24 = float(np.mean((lp24 - y24) ** 2))
        print(f"\nTarget: {target} (JSON parity err={parity_err:.2e})")
        for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
            b24 = (1 - alpha) * lp24 + alpha * p24_py
            b25 = (1 - alpha) * lp25 + alpha * p25_py
            bs24 = float(np.mean((b24 - y24) ** 2))
            bs25 = float(np.mean((b25 - y25) ** 2))
            ci24 = paired_gw_bootstrap_mean_ci(gw24, (b24 - y24) ** 2, (lp24 - y24) ** 2)
            ci25 = paired_gw_bootstrap_mean_ci(gw25, (b25 - y25) ** 2, (lp25 - y25) ** 2)
            print(f"  alpha={alpha:.2f} | 24/25 Brier={bs24:.5f} CI={ci24} | 25/26 Brier={bs25:.5f} CI={ci25}")
            if alpha > 0 and ci24[1] < 0 and bs24 < best_b24:
                best_b24 = bs24
                best_alpha = alpha

        # Check Rule 3 on best_alpha selected strictly on 2024/25
        keep = False
        if best_alpha > 0:
            b25_sel = (1 - best_alpha) * lp25 + best_alpha * p25_py
            ci25_sel = paired_gw_bootstrap_mean_ci(gw25, (b25_sel - y25) ** 2, (lp25 - y25) ** 2)
            keep = ci25_sel[1] < 0
        verdicts[target] = {"alpha": best_alpha if keep else 0.0, "keep": keep}
        print(f"  -> Rule 3 verdict ({target}): {'KEEP' if keep else 'REVERT'} (alpha={verdicts[target]['alpha']})")
        if keep:
            eval_24_bundle[target] = {"alpha": best_alpha, "model": j24}
            eval_25_bundle[target] = {"alpha": best_alpha, "model": j25}

    # Save diagnostic report + production model only for passing targets
    out_dir = os.path.join(os.getcwd(), "server", "models")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(CACHE_DIR, "ml-minutes-verdicts.json"), "w") as f:
        json.dump(verdicts, f, indent=2)

    if any(v["keep"] for v in verdicts.values()):
        with open(os.path.join(CACHE_DIR, "ml-minutes-eval2425.json"), "w") as f:
            json.dump(eval_24_bundle, f)
        with open(os.path.join(CACHE_DIR, "ml-minutes-eval2526.json"), "w") as f:
            json.dump(eval_25_bundle, f)
        prod_models = {}
        for target, v in verdicts.items():
            if not v["keep"]:
                continue
            X23, y23, _, _ = to_xy(d23, target)
            X24, y24, _, _ = to_xy(d24, target)
            X25, y25, _, _ = to_xy(d25, target)
            clf = HistGradientBoostingClassifier(
                max_leaf_nodes=15, max_depth=4, min_samples_leaf=80,
                l2_regularization=5.0, learning_rate=0.04, max_iter=150,
                early_stopping=True, validation_fraction=0.15, random_state=42,
            )
            clf.fit(np.vstack([X23, X24, X25]), np.concatenate([y23, y24, y25]))
            prod_models[target] = {"alpha": v["alpha"], "model": export_hgb_to_json(clf, feat_names, "binary", f"hgb-min-{target}-v1")}
        with open(os.path.join(out_dir, "gbdt-minutes.json"), "w") as f:
            json.dump(prod_models, f)
        print("Saved passing production minutes model -> server/models/gbdt-minutes.json")


def train_and_eval_residuals():
    d23 = load_dataset("ml-dataset-2324.json")
    d24 = load_dataset("ml-dataset-2425.json")
    d25 = load_dataset("ml-dataset-2526.json")
    feat_names = d23["residualFeatures"]
    val_idx = feat_names.index("laggedValue")
    nfx_idx = feat_names.index("nFx")

    print("\n=== PHASE 2.5: POSITION-SPECIFIC HIST-GBDT RESIDUAL STACKERS (STRICT OUT-OF-SEASON) ===")
    verdicts = {}
    prod_models = {}
    eval_24_res = {}
    eval_25_res = {}
    for pos in ["GKP", "DEF", "MID", "FWD"]:
        def filter_pos(ds):
            sub = [r for r in ds["rows"] if r["position"] == pos]
            X = np.array([r["residualX"] for r in sub], dtype=np.float64)
            y_act = np.array([r["actualPoints"] for r in sub], dtype=np.float64)
            y_phy = np.array([r["yPhysics"] for r in sub], dtype=np.float64)
            gws = np.array([r["gw"] for r in sub], dtype=np.int32)
            return X, y_act, y_phy, y_act - y_phy, gws

        X23, ya23, yp23, res23, _ = filter_pos(d23)
        X24, ya24, yp24, res24, gw24 = filter_pos(d24)
        X25, ya25, yp25, res25, gw25 = filter_pos(d25)

        def fit_reg(Xtr, rtr):
            reg = HistGradientBoostingRegressor(
                max_leaf_nodes=12, max_depth=3, min_samples_leaf=120,
                l2_regularization=15.0, learning_rate=0.03, max_iter=120,
                early_stopping=True, validation_fraction=0.15, random_state=42,
            )
            reg.fit(Xtr, rtr)
            return reg

        m24 = fit_reg(X23, res23)
        j24 = export_hgb_to_json(m24, feat_names, "regression", f"hgb-res-{pos}-eval2425")
        pr24_py = m24.predict(X24)
        pr24_js = predict_json_raw(j24, X24[:200])
        parity_err = float(np.max(np.abs(pr24_py[:200] - pr24_js)))
        assert parity_err < 1e-4, f"Residual JSON parity mismatch: {parity_err}"

        m25 = fit_reg(np.vstack([X23, X24]), np.concatenate([res23, res24]))
        pr25_py = m25.predict(X25)

        rmse24_base = math.sqrt(float(np.mean((yp24 - ya24) ** 2)))
        rmse25_base = math.sqrt(float(np.mean((yp25 - ya25) ** 2)))
        print(f"\nPosition: {pos} (n24={len(ya24)}, n25={len(ya25)}, baseRMSE 24={rmse24_base:.4f} / 25={rmse25_base:.4f}, parity={parity_err:.2e})")

        best_w = 0.0
        best_r24 = rmse24_base
        for w in [0.25, 0.5, 0.75, 1.0]:
            p24 = np.clip(yp24 + w * pr24_py, 0.0, 25.0)
            p25 = np.clip(yp25 + w * pr25_py, 0.0, 25.0)
            r24 = math.sqrt(float(np.mean((p24 - ya24) ** 2)))
            r25 = math.sqrt(float(np.mean((p25 - ya25) ** 2)))
            ci24 = paired_gw_bootstrap_rmse_ci(gw24, (p24 - ya24) ** 2, (yp24 - ya24) ** 2)
            ci25 = paired_gw_bootstrap_rmse_ci(gw25, (p25 - ya25) ** 2, (yp25 - ya25) ** 2)
            # Check premium >=£7m and DGW bias diagnostics
            prem24 = X24[:, val_idx] >= 7.0
            prem25 = X25[:, val_idx] >= 7.0
            dgw24 = X24[:, nfx_idx] >= 2
            dgw25 = X25[:, nfx_idx] >= 2
            pb24 = float(np.mean(p24[prem24] - ya24[prem24])) if prem24.any() else 0.0
            pb25 = float(np.mean(p25[prem25] - ya25[prem25])) if prem25.any() else 0.0
            db24 = float(np.mean(p24[dgw24] - ya24[dgw24])) if dgw24.any() else 0.0
            db25 = float(np.mean(p25[dgw25] - ya25[dgw25])) if dgw25.any() else 0.0
            print(f"  w={w:.2f} | 24/25 RMSE={r24:.4f} CI={ci24} premBias={pb24:+.3f} dgwBias={db24:+.3f} | 25/26 RMSE={r25:.4f} CI={ci25} premBias={pb25:+.3f} dgwBias={db25:+.3f}")
            if ci24[1] < 0 and r24 < best_r24:
                best_r24 = r24
                best_w = w

        keep = False
        if best_w > 0:
            p25_sel = np.clip(yp25 + best_w * pr25_py, 0.0, 25.0)
            ci25_sel = paired_gw_bootstrap_rmse_ci(gw25, (p25_sel - ya25) ** 2, (yp25 - ya25) ** 2)
            keep = ci25_sel[1] < 0
        verdicts[pos] = {"weight": best_w if keep else 0.0, "keep": keep}
        print(f"  -> Rule 3 verdict ({pos}): {'KEEP' if keep else 'REVERT'} (weight={verdicts[pos]['weight']})")

        if keep:
            m25_full = fit_reg(np.vstack([X23, X24]), np.concatenate([res23, res24]))
            eval_24_res[pos] = {"weight": best_w, "model": j24}
            eval_25_res[pos] = {"weight": best_w, "model": export_hgb_to_json(m25_full, feat_names, "regression", f"hgb-res-{pos}-eval2526")}
            reg_prod = fit_reg(np.vstack([X23, X24, X25]), np.concatenate([res23, res24, res25]))
            prod_models[pos] = {"weight": best_w, "model": export_hgb_to_json(reg_prod, feat_names, "regression", f"hgb-res-{pos}-v1")}

    with open(os.path.join(CACHE_DIR, "ml-residuals-eval2425.json"), "w") as f:
        json.dump(eval_24_res, f)
    with open(os.path.join(CACHE_DIR, "ml-residuals-eval2526.json"), "w") as f:
        json.dump(eval_25_res, f)

    with open(os.path.join(CACHE_DIR, "ml-residuals-verdicts.json"), "w") as f:
        json.dump(verdicts, f, indent=2)
    if prod_models:
        out_dir = os.path.join(os.getcwd(), "server", "models")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "gbdt-residuals.json"), "w") as f:
            json.dump(prod_models, f)
        print(f"Saved passing residual models ({list(prod_models.keys())}) -> server/models/gbdt-residuals.json")


if __name__ == "__main__":
    train_and_eval_minutes()
    train_and_eval_residuals()
