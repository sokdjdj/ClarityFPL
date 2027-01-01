"""
Task 3: Out-of-season HistGradientBoosting horizon minutes trainer (h=2, h=3-4, h=5-6).
Uses GW-grouped early stopping and paired GW-clustered 95% bootstrap CIs on Brier score.
"""
import argparse
import json
import os
import numpy as np
from train_models import (
    CACHE_DIR,
    export_hgb_to_json,
    fit_clf_gw_grouped,
    paired_gw_bootstrap_mean_ci,
    predict_json_raw,
    sigmoid,
)


def load_h(name: str):
    with open(os.path.join(CACHE_DIR, name), "r") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.75)
    ap.add_argument("--write-prod", action="store_true")
    ap.add_argument("--buckets", default="h2,h34,h56")
    args = ap.parse_args()
    alpha = args.alpha
    selected_buckets = [b.strip() for b in args.buckets.split(",") if b.strip()]

    d23 = load_h("ml-horizon-2324.json")
    d24 = load_h("ml-horizon-2425.json")
    d25 = load_h("ml-horizon-2526.json")
    feat_names = d23["features"]

    print(f"=== TASK 3 HORIZON MINUTES GBDT ({len(feat_names)} feats, alpha={alpha:.2f}, GW-grouped early stop) ===")
    eval24, eval25, prod, verdicts = {}, {}, {}, {}

    for bucket in selected_buckets:
        eval24[bucket] = {}
        eval25[bucket] = {}
        prod[bucket] = {}
        verdicts[bucket] = {}
        print(f"\n--- Bucket {bucket} ---")
        for target in ["started", "played60", "played"]:
            lp_key = {"started": "logPStart", "played60": "logP60", "played": "logPPlay"}[target]

            def sel(ds, season_code: int):
                sub = [r for r in ds["rows"] if r["bucket"] == bucket]
                X = np.array([r["x"] for r in sub], dtype=np.float64)
                y = np.array([r[target] for r in sub], dtype=np.int32)
                gw = np.array([r["gw"] for r in sub], dtype=np.int32)
                seas = np.full(len(sub), season_code, dtype=np.int32)
                lp = np.array([r[lp_key] for r in sub], dtype=np.float64)
                return X, y, seas, gw, lp

            X23, y23, s23, gw23, _ = sel(d23, 23)
            X24, y24, s24, gw24, lp24 = sel(d24, 24)
            X25, y25, s25, gw25, lp25 = sel(d25, 25)

            m24, it24 = fit_clf_gw_grouped(X23, y23, s23, gw23)
            j24 = export_hgb_to_json(m24, feat_names, "binary", f"hgb-hz-{bucket}-{target}-eval2425")
            p24_py = m24.predict_proba(X24)[:, 1]
            p24_js = sigmoid(predict_json_raw(j24, X24[:200]))
            pe = float(np.max(np.abs(p24_py[:200] - p24_js)))
            assert pe < 1e-4, f"Parity mismatch {pe}"

            m25, it25 = fit_clf_gw_grouped(
                np.vstack([X23, X24]), np.concatenate([y23, y24]),
                np.concatenate([s23, s24]), np.concatenate([gw23, gw24]),
            )
            j25 = export_hgb_to_json(m25, feat_names, "binary", f"hgb-hz-{bucket}-{target}-eval2526")
            p25_py = m25.predict_proba(X25)[:, 1]

            q24 = (1 - alpha) * lp24 + alpha * p24_py
            q25 = (1 - alpha) * lp25 + alpha * p25_py
            b24_base = float(np.mean((lp24 - y24) ** 2))
            b25_base = float(np.mean((lp25 - y25) ** 2))
            b24 = float(np.mean((q24 - y24) ** 2))
            b25 = float(np.mean((q25 - y25) ** 2))
            ci24 = paired_gw_bootstrap_mean_ci(gw24, (q24 - y24) ** 2, (lp24 - y24) ** 2)
            ci25 = paired_gw_bootstrap_mean_ci(gw25, (q25 - y25) ** 2, (lp25 - y25) ** 2)
            keep = (ci24[1] < 0) and (ci25[1] < 0)
            verdicts[bucket][target] = {"alpha": alpha if keep else 0.0, "keep": keep, "ci24": ci24, "ci25": ci25}
            print(
                f"  {target} (it24={it24}, it25={it25}, parity={pe:.2e}) | "
                f"24/25 {b24_base:.5f}->{b24:.5f} CI={ci24} | 25/26 {b25_base:.5f}->{b25:.5f} CI={ci25} | "
                f"{'KEEP' if keep else 'REVERT'}"
            )
            if keep:
                eval24[bucket][target] = {"alpha": alpha, "model": j24}
                eval25[bucket][target] = {"alpha": alpha, "model": j25}
                if args.write_prod:
                    m_prod, it_prod = fit_clf_gw_grouped(
                        np.vstack([X23, X24, X25]), np.concatenate([y23, y24, y25]),
                        np.concatenate([s23, s24, s25]), np.concatenate([gw23, gw24, gw25]),
                    )
                    prod[bucket][target] = {
                        "alpha": alpha,
                        "model": export_hgb_to_json(m_prod, feat_names, "binary", f"hgb-hz-{bucket}-{target}-v6"),
                    }
                    print(f"    production {bucket}/{target}: best_iter={it_prod}")

    if not args.write_prod:
        with open(os.path.join(CACHE_DIR, "ml-horizon-verdicts.json"), "w") as f:
            json.dump(verdicts, f, indent=2)
        with open(os.path.join(CACHE_DIR, "ml-horizon-eval2425.json"), "w") as f:
            json.dump(eval24, f)
        with open(os.path.join(CACHE_DIR, "ml-horizon-eval2526.json"), "w") as f:
            json.dump(eval25, f)
    else:
        non_empty = {k: v for k, v in prod.items() if v}
        out_path = os.path.join(os.getcwd(), "server", "models", "gbdt-horizon-minutes.json")
        with open(out_path, "w") as f:
            json.dump(non_empty, f)
        print(f"Saved production horizon minutes model ({list(non_empty.keys())}) -> {out_path}")


if __name__ == "__main__":
    main()
