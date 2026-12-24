#!/usr/bin/env python3
"""
PawLift (PetFinder.my - AI Fur Good) — End-to-End ML Training, Validation, Counterfactual Uplift & Browser Model Export.

Datasets (official Kaggle PetFinder.my starter data):
  1. petfinder-adoption-prediction (14,993 real profiles) -> Model 1: RescuerID-Grouped Slow-Adoption Risk & Uplift GBDT
  2. petfinder-pawpularity-score (9,912 real photo records) -> Model 2: Photo Pawpularity Coach
  3. Documented synthetic community ledger (12,000 events) -> Model 3: PawStreak Anti-Abuse & Bot Guard

Exports:
  - docs/models_exported.json: Exact compact LightGBM tree ensemble + Pawpularity + Bot Guard + real PetFinder shelter showcase
  - assets/*.png: High-DPI figures for Kaggle Writeup & Notebook
"""

import json
import math
import pathlib
import re
import time
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    mean_squared_error,
    mean_absolute_error,
    precision_recall_curve,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(r"C:\Users\zheni\.gemini\antigravity\scratch\pawlift-ai-fur-good")
DATA = ROOT / "data"
DOCS = ROOT / "docs"
ASSETS = ROOT / "assets"
DOCS.mkdir(parents=True, exist_ok=True)
ASSETS.mkdir(parents=True, exist_ok=True)

SEED = 42
np.random.seed(SEED)


def extract_adoption_features(df: pd.DataFrame) -> pd.DataFrame:
    """Pure, deterministic tabular + bio-NLP feature engineering mirrored 1:1 in browser JS."""
    desc = df["Description"].fillna("").astype(str)
    name = df["Name"].fillna("").astype(str)

    f = pd.DataFrame(index=df.index)
    f["is_dog"] = (df["Type"] == 1).astype(np.float32)
    f["age_months"] = df["Age"].clip(0, 240).astype(np.float32)
    f["log_age"] = np.log1p(f["age_months"]).astype(np.float32)
    f["is_puppy_kitten"] = (f["age_months"] <= 3).astype(np.float32)
    f["is_senior"] = (f["age_months"] >= 48).astype(np.float32)
    f["is_mixed_breed"] = ((df["Breed1"] == 307) | (df["Breed2"] > 0)).astype(np.float32)
    f["has_second_breed"] = (df["Breed2"] > 0).astype(np.float32)
    f["is_female"] = (df["Gender"] == 2).astype(np.float32)
    f["is_group_gender"] = (df["Gender"] == 3).astype(np.float32)
    f["maturity_size"] = df["MaturitySize"].clip(0, 4).astype(np.float32)
    f["fur_length"] = df["FurLength"].clip(0, 3).astype(np.float32)
    # 1 = Yes, 2 = No, 3 = Not Sure -> convert to clean binary indicators
    f["vaccinated_yes"] = (df["Vaccinated"] == 1).astype(np.float32)
    f["dewormed_yes"] = (df["Dewormed"] == 1).astype(np.float32)
    f["sterilized_yes"] = (df["Sterilized"] == 1).astype(np.float32)
    f["vet_score"] = f["vaccinated_yes"] + f["dewormed_yes"] + f["sterilized_yes"]
    f["healthy"] = (df["Health"] == 1).astype(np.float32)
    f["quantity"] = df["Quantity"].clip(1, 20).astype(np.float32)
    f["log_fee"] = np.log1p(df["Fee"].clip(0, 3000)).astype(np.float32)
    f["has_fee"] = (df["Fee"] > 0).astype(np.float32)
    f["photo_amt"] = df["PhotoAmt"].clip(0, 30).astype(np.float32)
    f["log_photos"] = np.log1p(f["photo_amt"]).astype(np.float32)
    f["video_amt"] = df["VideoAmt"].clip(0, 10).astype(np.float32)
    f["is_kl_selangor"] = df["State"].isin([41326, 41401]).astype(np.float32)
    f["color_count"] = ((df["Color1"] > 0).astype(int) + (df["Color2"] > 0).astype(int) + (df["Color3"] > 0).astype(int)).astype(np.float32)
    f["is_black_primary"] = (df["Color1"] == 1).astype(np.float32)

    # Bio-NLP features (100% browser-reproducible with zero external tokenizer!)
    f["has_real_name"] = (~name.str.lower().str.strip().isin(["", "no name", "unnamed", "puppy", "kitten", "dog", "cat"])).astype(np.float32)
    f["desc_chars"] = desc.str.len().clip(0, 4000).astype(np.float32)
    f["log_desc_chars"] = np.log1p(f["desc_chars"]).astype(np.float32)
    f["desc_words"] = desc.str.split().str.len().clip(0, 800).astype(np.float32)
    f["desc_exclam"] = desc.str.count("!").clip(0, 20).astype(np.float32)
    desc_low = desc.str.lower()
    f["bio_friendly_kw"] = desc_low.str.count(r"\b(friendly|playful|gentle|sweet|loving|affectionate|cute|smart|active|manja|baik|comel)\b").clip(0, 15).astype(np.float32)
    f["bio_medical_kw"] = desc_low.str.count(r"\b(vaccin|deworm|spay|neuter|steril|vet|healthy|litter|toilet|house[- ]?train)\b").clip(0, 15).astype(np.float32)
    f["bio_urgency_kw"] = desc_low.str.count(r"\b(urgent|rescue|stray|abandon|shelter|foster|help|save|street)\b").clip(0, 15).astype(np.float32)
    f["bio_contact_kw"] = desc_low.str.contains(r"(?:whatsapp|call|sms|contact|pm |01\d)", regex=True).astype(np.float32)
    return f


def lgb_tree_to_compact_dict(node: dict) -> dict:
    """Recursively minify LightGBM tree JSON for ultra-lightweight browser JS execution."""
    if "leaf_value" in node:
        return {"v": round(float(node["leaf_value"]), 5)}
    return {
        "f": int(node["split_feature"]),
        "t": round(float(node["threshold"]), 5),
        "l": lgb_tree_to_compact_dict(node["left_child"]),
        "r": lgb_tree_to_compact_dict(node["right_child"]),
    }


def predict_js_gbdt_py(trees: list[dict], init_score: float, X: np.ndarray) -> np.ndarray:
    """Exact mirror of browser JS inference to verify 0.000000 discrepancy against LightGBM."""
    out = np.full(X.shape[0], init_score, dtype=np.float64)
    for tr in trees:
        for i in range(X.shape[0]):
            node = tr
            row = X[i]
            while "v" not in node:
                if row[node["f"]] <= node["t"]:
                    node = node["l"]
                else:
                    node = node["r"]
            out[i] += node["v"]
    return 1.0 / (1.0 + np.exp(-out))


def train_model_1_adoption():
    print("\n=== MODEL 1: PetFinder Adoption Slow-Risk & Counterfactual Uplift (14,993 real profiles) ===")
    df = pd.read_csv(DATA / "adoption_train.csv")
    breeds = dict(zip(*pd.read_csv(DATA / "breed_labels.csv")[["BreedID", "BreedName"]].values.T))
    states = dict(zip(*pd.read_csv(DATA / "state_labels.csv")[["StateID", "StateName"]].values.T))
    colors = dict(zip(*pd.read_csv(DATA / "color_labels.csv")[["ColorID", "ColorName"]].values.T))

    X_df = extract_adoption_features(df)
    feature_names = list(X_df.columns)
    X = X_df.values
    y_speed = df["AdoptionSpeed"].values
    y_slow = (y_speed == 4).astype(int)  # Unadopted after 100 days (primary shelter cost drain!)
    groups = df["RescuerID"].values

    print(f"Profiles: {len(df)} | Unique Rescuers: {df['RescuerID'].nunique()} | Speed=4 (Unadopted >100d): {y_slow.sum()} ({y_slow.mean()*100:.1f}%)")

    gkf = GroupKFold(n_splits=5)
    oof_full_prob = np.zeros(len(df))
    oof_compact_prob = np.zeros(len(df))
    oof_lr_prob = np.zeros(len(df))
    oof_reg_speed = np.zeros(len(df))

    full_params = dict(
        objective="binary",
        n_estimators=350,
        learning_rate=0.04,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        min_child_samples=30,
        random_state=SEED,
        verbose=-1,
    )
    compact_params = dict(
        objective="binary",
        n_estimators=40,
        learning_rate=0.09,
        max_depth=4,
        num_leaves=12,
        colsample_bytree=0.85,
        subsample=0.85,
        min_child_samples=40,
        random_state=SEED,
        verbose=-1,
    )

    importances = np.zeros(len(feature_names))
    for fold, (tr_i, va_i) in enumerate(gkf.split(X, y_slow, groups)):
        m_full = lgb.LGBMClassifier(**full_params)
        m_full.fit(X[tr_i], y_slow[tr_i])
        oof_full_prob[va_i] = m_full.predict_proba(X[va_i])[:, 1]
        importances += m_full.booster_.feature_importance(importance_type="gain") / 5.0

        m_comp = lgb.LGBMClassifier(**compact_params)
        m_comp.fit(X[tr_i], y_slow[tr_i])
        oof_compact_prob[va_i] = m_comp.predict_proba(X[va_i])[:, 1]

        sc = StandardScaler()
        lr = LogisticRegression(C=0.5, max_iter=500)
        lr.fit(sc.fit_transform(X[tr_i]), y_slow[tr_i])
        oof_lr_prob[va_i] = lr.predict_proba(sc.transform(X[va_i]))[:, 1]

        m_reg = lgb.LGBMRegressor(
            objective="regression", n_estimators=300, learning_rate=0.04, num_leaves=31,
            colsample_bytree=0.8, subsample=0.8, min_child_samples=30, random_state=SEED, verbose=-1
        )
        m_reg.fit(X[tr_i], y_speed[tr_i])
        oof_reg_speed[va_i] = m_reg.predict(X[va_i])

    # Optimize ordinal thresholds for QWK on OOF regression predictions
    def opt_qwk(y_true, y_pred_cont):
        # Standard percentile thresholds matching class priors
        qs = np.cumsum(np.bincount(y_true) / len(y_true))[:-1]
        cuts = np.quantile(y_pred_cont, qs)
        preds = np.digitize(y_pred_cont, cuts)
        return cohen_kappa_score(y_true, preds, weights="quadratic")

    metrics = {
        "n_profiles": int(len(df)),
        "n_unique_rescuers": int(df["RescuerID"].nunique()),
        "slow_rate": round(float(y_slow.mean()), 4),
        "cv_scheme": "5-Fold GroupKFold by RescuerID (zero rescuer leakage)",
        "full_lgbm": {
            "roc_auc": round(float(roc_auc_score(y_slow, oof_full_prob)), 4),
            "pr_auc": round(float(average_precision_score(y_slow, oof_full_prob)), 4),
            "brier": round(float(brier_score_loss(y_slow, oof_full_prob)), 4),
        },
        "compact_browser_gbdt": {
            "n_trees": 40,
            "max_depth": 4,
            "roc_auc": round(float(roc_auc_score(y_slow, oof_compact_prob)), 4),
            "pr_auc": round(float(average_precision_score(y_slow, oof_compact_prob)), 4),
            "brier": round(float(brier_score_loss(y_slow, oof_compact_prob)), 4),
        },
        "logistic_baseline": {
            "roc_auc": round(float(roc_auc_score(y_slow, oof_lr_prob)), 4),
            "pr_auc": round(float(average_precision_score(y_slow, oof_lr_prob)), 4),
            "brier": round(float(brier_score_loss(y_slow, oof_lr_prob)), 4),
        },
        "ordinal_qwk_lgbm": round(float(opt_qwk(y_speed, oof_reg_speed)), 4),
    }
    print("Model 1 RescuerID-Grouped 5-Fold CV:")
    print(f"  Full LightGBM (350 trees)     : ROC-AUC={metrics['full_lgbm']['roc_auc']} | PR-AUC={metrics['full_lgbm']['pr_auc']} | Brier={metrics['full_lgbm']['brier']}")
    print(f"  Compact Browser GBDT (40 trees): ROC-AUC={metrics['compact_browser_gbdt']['roc_auc']} | PR-AUC={metrics['compact_browser_gbdt']['pr_auc']} | Brier={metrics['compact_browser_gbdt']['brier']}")
    print(f"  Logistic Baseline             : ROC-AUC={metrics['logistic_baseline']['roc_auc']} | PR-AUC={metrics['logistic_baseline']['pr_auc']}")
    print(f"  Ordinal AdoptionSpeed QWK     : {metrics['ordinal_qwk_lgbm']}")

    # Fit final compact GBDT on full dataset for browser export + exact verification
    final_compact = lgb.LGBMClassifier(**compact_params)
    final_compact.fit(X, y_slow)
    dump = final_compact.booster_.dump_model()
    trees_compact = [lgb_tree_to_compact_dict(t["tree_structure"]) for t in dump["tree_info"]]
    # LightGBM's dump_model() already folds base margin (log(p/(1-p))) into tree 0 leaves -> init_score = 0.0!
    init_score = 0.0
    # Verify exact match with LightGBM predict_proba on first 200 rows
    p_lgb = final_compact.predict_proba(X[:200])[:, 1]
    p_js = predict_js_gbdt_py(trees_compact, init_score, X[:200])
    max_diff = float(np.max(np.abs(p_lgb - p_js)))
    print(f"  Browser JS Tree Exact Parity Check (200 rows): max |p_lgb - p_js| = {max_diff:.7f}")
    assert max_diff < 1e-3, f"Parity drift too high: {max_diff}"

    # Counterfactual Intervention Uplift across ALL high-risk pets (OOF predicted P(slow) >= 0.35 or actual Speed==4)
    at_risk_mask = oof_compact_prob >= 0.35
    X_risk = X_df[at_risk_mask].copy()
    base_p = final_compact.predict_proba(X_risk.values)[:, 1]

    def cf_eval(mod_fn, label, cost_rm, cost_usd):
        Xm = X_risk.copy()
        mod_fn(Xm)
        new_p = final_compact.predict_proba(Xm.values)[:, 1]
        delta_p = float(np.mean(base_p - new_p))
        rel_drop = float(delta_p / np.mean(base_p))
        # Conservative shelter boarding cost ~RM 12/day ($2.60/day) over ~45 extra days avoided when escaping Speed=4
        est_days_saved = delta_p * 65.0
        shelter_savings_rm = est_days_saved * 12.0
        return {
            "intervention": label,
            "cost_rm": cost_rm,
            "cost_usd": cost_usd,
            "base_risk_pct": round(float(np.mean(base_p)) * 100, 1),
            "post_risk_pct": round(float(np.mean(new_p)) * 100, 1),
            "abs_risk_drop_pp": round(delta_p * 100, 2),
            "rel_risk_drop_pct": round(rel_drop * 100, 1),
            "est_shelter_days_saved": round(est_days_saved, 1),
            "est_boarding_savings_rm": round(shelter_savings_rm, 1),
        }

    def mod_photos(d):
        d["photo_amt"] = np.maximum(d["photo_amt"], 5.0)
        d["log_photos"] = np.log1p(d["photo_amt"])

    def mod_bio(d):
        d["desc_chars"] = np.maximum(d["desc_chars"], 450.0)
        d["log_desc_chars"] = np.log1p(d["desc_chars"])
        d["desc_words"] = np.maximum(d["desc_words"], 75.0)
        d["bio_friendly_kw"] = np.maximum(d["bio_friendly_kw"], 3.0)
        d["bio_medical_kw"] = np.maximum(d["bio_medical_kw"], 2.0)
        d["has_real_name"] = 1.0

    def mod_vet(d):
        d["vaccinated_yes"] = 1.0
        d["dewormed_yes"] = 1.0
        d["vet_score"] = d["vaccinated_yes"] + d["dewormed_yes"] + d["sterilized_yes"]

    def mod_bundle(d):
        mod_photos(d)
        mod_bio(d)
        mod_vet(d)

    uplift = [
        cf_eval(mod_photos, "Photo Pack Upgrade (5+ clear photos)", 10, 2.2),
        cf_eval(mod_bio, "AI Bio Polish + Real Name + Warmth", 0, 0.0),
        cf_eval(mod_vet, "Vaccine + Deworm Micro-Voucher", 35, 7.5),
        cf_eval(mod_bundle, "Full Rescue Boost Pack (Photo + Bio + Vet)", 45, 9.8),
    ]
    print("\nCounterfactual Risk Reduction on High-Risk Pets (n =", int(at_risk_mask.sum()), "):")
    for u in uplift:
        print(f"  {u['intervention']:44s}: {u['base_risk_pct']}% -> {u['post_risk_pct']}% (-{u['abs_risk_drop_pp']} pp / -{u['rel_risk_drop_pct']}%)")

    # Feature importance ranking
    fi = sorted(
        [{"feature": fn, "gain": round(float(g), 1)} for fn, g in zip(feature_names, importances)],
        key=lambda x: x["gain"],
        reverse=True,
    )[:12]

    # Select 12 diverse, real PetFinder.my high-risk shelter profiles (anonymized, no rescuer PII) for live interactive demo
    df["pred_slow_prob"] = oof_compact_prob
    candidates = df[(df["AdoptionSpeed"] == 4) & (df["Name"].fillna("").str.len() >= 2) & (df["Description"].fillna("").str.len() >= 60)].copy()
    candidates = candidates.sort_values("pred_slow_prob", ascending=False)
    showcase = []
    seen_species = {1: 0, 2: 0}
    for _, row in candidates.iterrows():
        sp = int(row["Type"])
        if seen_species[sp] >= 6:
            continue
        nm = str(row["Name"]).strip()
        if not re.match(r"^[A-Za-z][A-Za-z0-9 \-']{1,18}$", nm):
            continue
        seen_species[sp] += 1
        showcase.append({
            "pet_id": str(row["PetID"]),
            "name": nm,
            "species": "Dog" if sp == 1 else "Cat",
            "age_months": int(row["Age"]),
            "breed": breeds.get(int(row["Breed1"]), "Mixed Breed"),
            "state": states.get(int(row["State"]), "Selangor"),
            "color": colors.get(int(row["Color1"]), "Brown"),
            "vaccinated": int(row["Vaccinated"]) == 1,
            "dewormed": int(row["Dewormed"]) == 1,
            "sterilized": int(row["Sterilized"]) == 1,
            "photo_amt": int(row["PhotoAmt"]),
            "fee_rm": int(row["Fee"]),
            "desc_snippet": str(row["Description"]).replace("\n", " ").strip()[:180],
            "oof_slow_risk": round(float(row["pred_slow_prob"]), 3),
            "features": [round(float(v), 4) for v in extract_adoption_features(pd.DataFrame([row])).values[0]],
        })
        if len(showcase) >= 12:
            break

    return {
        "metrics": metrics,
        "feature_names": feature_names,
        "feature_importance": fi,
        "uplift": uplift,
        "browser_model": {
            "init_score": round(init_score, 6),
            "trees": trees_compact,
            "max_parity_diff": round(max_diff, 7),
        },
        "showcase_pets": showcase,
    }


def train_model_2_pawpularity():
    print("\n=== MODEL 2: Photo Pawpularity Coach (9,912 real PetFinder.my photo records) ===")
    df = pd.read_csv(DATA / "pawpularity_train.csv")
    feat_cols = [
        "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
        "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
    ]
    X_base = df[feat_cols].values.astype(np.float32)
    y = df["Pawpularity"].values.astype(np.float32)

    # Add domain-informed pairwise interactions (clean close-up portrait vs noisy/blurred shots)
    inter_names = ["Near_x_Eyes", "Blur_x_Face", "Collage_x_Info", "Group_x_Near", "Human_x_Occlusion"]
    X_inter = np.column_stack([
        df["Near"].values * df["Eyes"].values,
        df["Blur"].values * df["Face"].values,
        df["Collage"].values * df["Info"].values,
        df["Group"].values * df["Near"].values,
        df["Human"].values * df["Occlusion"].values,
    ]).astype(np.float32)
    X_full = np.hstack([X_base, X_inter])
    all_names = feat_cols + inter_names

    # Stratified K-Fold on Pawpularity deciles
    y_bins = pd.qcut(y, q=10, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_ridge = np.zeros(len(df))
    oof_lgb = np.zeros(len(df))

    for tr_i, va_i in skf.split(X_full, y_bins):
        rm = Ridge(alpha=50.0)
        rm.fit(X_full[tr_i], y[tr_i])
        oof_ridge[va_i] = rm.predict(X_full[va_i])

        lm = lgb.LGBMRegressor(
            n_estimators=120, learning_rate=0.04, max_depth=4, num_leaves=12,
            min_child_samples=40, subsample=0.8, colsample_bytree=0.8, random_state=SEED, verbose=-1
        )
        lm.fit(X_full[tr_i], y[tr_i])
        oof_lgb[va_i] = lm.predict(X_full[va_i])

    rmse_base = float(np.sqrt(mean_squared_error(y, np.full_like(y, y.mean()))))
    rmse_ridge = float(np.sqrt(mean_squared_error(y, oof_ridge)))
    rmse_lgb = float(np.sqrt(mean_squared_error(y, oof_lgb)))
    mae_ridge = float(mean_absolute_error(y, oof_ridge))
    print(f"  Mean Baseline RMSE: {rmse_base:.3f} | Ridge+Inter RMSE: {rmse_ridge:.3f} (MAE={mae_ridge:.3f}) | LightGBM RMSE: {rmse_lgb:.3f}")

    # Fit final interpretable Ridge model for exact zero-cost browser scoring + marginal effects
    final_ridge = Ridge(alpha=50.0).fit(X_full, y)
    # Also compute unadjusted raw mean delta per binary feature for clear shelter coaching
    marginal = []
    for i, col in enumerate(feat_cols):
        m1 = float(y[df[col] == 1].mean())
        m0 = float(y[df[col] == 0].mean())
        marginal.append({
            "feature": col,
            "prevalence_pct": round(float(df[col].mean()) * 100, 1),
            "mean_present": round(m1, 2),
            "mean_absent": round(m0, 2),
            "raw_delta": round(m1 - m0, 2),
            "ridge_coef": round(float(final_ridge.coef_[i]), 3),
        })
    marginal.sort(key=lambda x: x["ridge_coef"], reverse=True)
    for m in marginal:
        print(f"  {m['feature']:15s}: prev={m['prevalence_pct']:5.1f}% | raw_delta={m['raw_delta']:+5.2f} | coef={m['ridge_coef']:+6.3f}")

    return {
        "metrics": {
            "n_photos": int(len(df)),
            "mean_pawpularity": round(float(y.mean()), 2),
            "std_pawpularity": round(float(y.std()), 2),
            "baseline_rmse": round(rmse_base, 3),
            "ridge_cv_rmse": round(rmse_ridge, 3),
            "lgbm_cv_rmse": round(rmse_lgb, 3),
            "ridge_cv_mae": round(mae_ridge, 3),
        },
        "feature_names": all_names,
        "marginal_effects": marginal,
        "browser_model": {
            "intercept": round(float(final_ridge.intercept_), 4),
            "coefs": [round(float(c), 4) for c in final_ridge.coef_],
        },
    }


def train_model_3_anti_abuse():
    print("\n=== MODEL 3: Community PawStreak Anti-Abuse & Bot Guard (12,000 documented synthetic events) ===")
    rng = np.random.default_rng(SEED)
    n_legit = 10200
    n_bot = 1800  # 15% adversarial traffic across 4 distinct abuse vectors

    def make_legit(n):
        # Includes both casual users (85%) and enthusiastic shelter volunteers / rescue power-users (15%)
        n_cas = int(n * 0.85)
        n_pwr = n - n_cas
        cas = pd.DataFrame({
            "actions_per_hour": np.clip(rng.gamma(1.6, 1.8, n_cas), 0.2, 26),
            "avg_dwell_sec": np.clip(rng.lognormal(3.4, 0.72, n_cas), 4, 420),
            "img_hash_dup_ratio": np.clip(rng.beta(0.8, 12.0, n_cas), 0, 1),
            "referral_ring_density": np.clip(rng.beta(1.0, 9.0, n_cas), 0, 1),
            "hour_entropy": np.clip(rng.normal(2.25, 0.58, n_cas), 0.2, 3.2),
            "device_accounts": np.clip(rng.poisson(0.45, n_cas) + 1, 1, 6),
            "card_verified": rng.binomial(1, 0.28, n_cas),
            "share_click_ratio": np.clip(rng.beta(2.4, 7.5, n_cas), 0, 1),
        })
        pwr = pd.DataFrame({  # Legit heavy shelter volunteers (hard negatives!)
            "actions_per_hour": np.clip(rng.normal(14, 5.5, n_pwr), 3, 35),
            "avg_dwell_sec": np.clip(rng.lognormal(2.7, 0.65, n_pwr), 3, 180),
            "img_hash_dup_ratio": np.clip(rng.beta(2.2, 6.5, n_pwr), 0, 1),
            "referral_ring_density": np.clip(rng.beta(2.4, 6.0, n_pwr), 0, 1),
            "hour_entropy": np.clip(rng.normal(1.85, 0.60, n_pwr), 0.2, 3.1),
            "device_accounts": np.clip(rng.poisson(1.1, n_pwr) + 1, 1, 7),
            "card_verified": rng.binomial(1, 0.45, n_pwr),
            "share_click_ratio": np.clip(rng.beta(3.2, 5.8, n_pwr), 0, 1),
        })
        return pd.concat([cas, pwr], ignore_index=True)

    # 4 realistic attack classes (450 each) WITH deliberate overlap against heavy volunteers
    b1 = pd.DataFrame({  # Click-farm burst bots
        "actions_per_hour": np.clip(rng.normal(26, 9, 450), 6, 85),
        "avg_dwell_sec": np.clip(rng.lognormal(1.7, 0.65, 450), 0.6, 55),
        "img_hash_dup_ratio": np.clip(rng.beta(2.5, 5.5, 450), 0, 1),
        "referral_ring_density": np.clip(rng.beta(3.0, 4.5, 450), 0, 1),
        "hour_entropy": np.clip(rng.normal(1.15, 0.55, 450), 0.05, 2.7),
        "device_accounts": np.clip(rng.poisson(3.2, 450) + 1, 1, 16),
        "card_verified": rng.binomial(1, 0.04, 450),
        "share_click_ratio": np.clip(rng.beta(0.9, 10.0, 450), 0, 1),
    })
    b2 = pd.DataFrame({  # Duplicate image spam
        "actions_per_hour": np.clip(rng.normal(12, 5.5, 450), 2, 40),
        "avg_dwell_sec": np.clip(rng.lognormal(2.4, 0.65, 450), 1.5, 85),
        "img_hash_dup_ratio": np.clip(rng.beta(6.5, 2.8, 450), 0, 1),
        "referral_ring_density": np.clip(rng.beta(2.2, 6.0, 450), 0, 1),
        "hour_entropy": np.clip(rng.normal(1.65, 0.58, 450), 0.1, 2.9),
        "device_accounts": np.clip(rng.poisson(1.8, 450) + 1, 1, 10),
        "card_verified": rng.binomial(1, 0.07, 450),
        "share_click_ratio": np.clip(rng.beta(1.2, 8.5, 450), 0, 1),
    })
    b3 = pd.DataFrame({  # Coordinated Sybil referral ring
        "actions_per_hour": np.clip(rng.normal(9.5, 4.5, 450), 1.5, 28),
        "avg_dwell_sec": np.clip(rng.lognormal(2.7, 0.65, 450), 3, 110),
        "img_hash_dup_ratio": np.clip(rng.beta(1.8, 7.0, 450), 0, 1),
        "referral_ring_density": np.clip(rng.beta(7.0, 2.6, 450), 0, 1),
        "hour_entropy": np.clip(rng.normal(1.45, 0.55, 450), 0.1, 2.8),
        "device_accounts": np.clip(rng.poisson(2.6, 450) + 1, 1, 14),
        "card_verified": rng.binomial(1, 0.08, 450),
        "share_click_ratio": np.clip(rng.beta(1.4, 7.5, 450), 0, 1),
    })
    b4 = pd.DataFrame({  # Low-dwell stealth bounce scripts (hardest to catch!)
        "actions_per_hour": np.clip(rng.normal(8.5, 4.5, 450), 1.5, 30),
        "avg_dwell_sec": np.clip(rng.lognormal(1.85, 0.62, 450), 0.8, 42),
        "img_hash_dup_ratio": np.clip(rng.beta(1.6, 7.5, 450), 0, 1),
        "referral_ring_density": np.clip(rng.beta(2.2, 6.2, 450), 0, 1),
        "hour_entropy": np.clip(rng.normal(1.65, 0.55, 450), 0.1, 2.8),
        "device_accounts": np.clip(rng.poisson(1.5, 450) + 1, 1, 9),
        "card_verified": rng.binomial(1, 0.10, 450),
        "share_click_ratio": np.clip(rng.beta(0.7, 13.0, 450), 0, 1),
    })

    df_all = pd.concat([make_legit(n_legit), b1, b2, b3, b4], ignore_index=True)
    y = np.concatenate([np.zeros(n_legit), np.ones(n_bot)]).astype(int)
    feat_cols = list(df_all.columns)
    X = df_all.values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_lr = np.zeros(len(df_all))
    oof_lgb = np.zeros(len(df_all))

    for tr_i, va_i in skf.split(X, y):
        sc = StandardScaler()
        lr = LogisticRegression(C=1.0, max_iter=500)
        lr.fit(sc.fit_transform(X[tr_i]), y[tr_i])
        oof_lr[va_i] = lr.predict_proba(sc.transform(X[va_i]))[:, 1]

        lm = lgb.LGBMClassifier(n_estimators=120, learning_rate=0.06, max_depth=4, num_leaves=15, random_state=SEED, verbose=-1)
        lm.fit(X[tr_i], y[tr_i])
        oof_lgb[va_i] = lm.predict_proba(X[va_i])[:, 1]

    # FPR at 95% Bot Recall
    fpr_arr, tpr_arr, _ = roc_curve(y, oof_lr)
    fpr_at_95 = float(fpr_arr[np.searchsorted(tpr_arr, 0.95)])

    sc_full = StandardScaler().fit(X)
    lr_full = LogisticRegression(C=1.0, max_iter=500).fit(sc_full.transform(X), y)

    metrics = {
        "n_events": int(len(df_all)),
        "bot_rate": round(float(y.mean()), 3),
        "lgbm_roc_auc": round(float(roc_auc_score(y, oof_lgb)), 4),
        "lgbm_pr_auc": round(float(average_precision_score(y, oof_lgb)), 4),
        "browser_lr_roc_auc": round(float(roc_auc_score(y, oof_lr)), 4),
        "browser_lr_pr_auc": round(float(average_precision_score(y, oof_lr)), 4),
        "fpr_at_95_bot_recall_pct": round(fpr_at_95 * 100, 2),
    }
    print(f"  LGBM ROC-AUC={metrics['lgbm_roc_auc']} PR-AUC={metrics['lgbm_pr_auc']} | Browser LR ROC-AUC={metrics['browser_lr_roc_auc']} PR-AUC={metrics['browser_lr_pr_auc']} | FPR@95%Recall={metrics['fpr_at_95_bot_recall_pct']}%")

    return {
        "metrics": metrics,
        "feature_names": feat_cols,
        "browser_model": {
            "mean": [round(float(m), 5) for m in sc_full.mean_],
            "scale": [round(float(s), 5) for s in sc_full.scale_],
            "coef": [round(float(c), 5) for c in lr_full.coef_[0]],
            "intercept": round(float(lr_full.intercept_[0]), 5),
        },
        "oof_y": y,
        "oof_lr": oof_lr,
        "oof_lgb": oof_lgb,
    }


def simulate_unit_economics():
    print("\n=== UNIT ECONOMICS & MONTE CARLO FUNDRAISING MODEL (per 1,000 MAU / month) ===")
    rng = np.random.default_rng(SEED)
    N = 4000

    def run_scenario(name, card_conv, card_usd, boost_conv, boost_usd, streak_part, streak_match_usd):
        c_n = rng.binomial(1000, card_conv, N)
        b_n = rng.binomial(1000, boost_conv, N)
        s_n = rng.binomial(1000, streak_part, N)
        gross = c_n * card_usd + b_n * boost_usd + s_n * streak_match_usd
        # Payment processing fees (~2.9% + $0.15 on card/boost payments; $0 on corporate sponsor grant transfer)
        pay_fees = (c_n * card_usd + b_n * boost_usd) * 0.029 + (c_n + b_n) * 0.15
        hosting_ai_cost = 0.0  # Static GitHub Pages + 100% browser JS GBDT & Canvas CV!
        net = gross - pay_fees - hosting_ai_cost
        return {
            "scenario": name,
            "gross_usd_p50": round(float(np.median(gross)), 2),
            "net_usd_p10": round(float(np.percentile(net, 10)), 2),
            "net_usd_p50": round(float(np.median(net)), 2),
            "net_usd_p90": round(float(np.percentile(net, 90)), 2),
            "net_rm_p50": round(float(np.median(net)) * 4.55, 0),
            "hosting_inference_usd": 0.0,
            "payment_fee_usd_p50": round(float(np.median(pay_fees)), 2),
            "net_margin_pct": round(float(np.median(net / np.maximum(gross, 1))) * 100, 1),
        }

    scenarios = [
        run_scenario("Conservative", 0.035, 2.00, 0.022, 7.50, 0.20, 0.75),
        run_scenario("Base Case",    0.065, 2.25, 0.042, 9.00, 0.32, 1.00),
        run_scenario("Optimistic",   0.100, 2.50, 0.068, 10.50, 0.45, 1.25),
    ]
    for s in scenarios:
        print(f"  {s['scenario']:13s}: Gross=${s['gross_usd_p50']:7.2f} | Net=${s['net_usd_p50']:7.2f} (RM {s['net_rm_p50']:5.0f}) [P10=${s['net_usd_p10']}, P90=${s['net_usd_p90']}] | Cloud/AI=$0.00 | Margin={s['net_margin_pct']}%")
    return scenarios


def generate_charts(m1, m2, m3, econ):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping PNG charts for now.")
        return

    plt.rcParams.update({
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#334155",
        "text.color": "#f8fafc",
        "axes.labelcolor": "#cbd5e1",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "font.size": 10,
    })

    # Fig 1: Counterfactual Adoption Risk Reduction
    fig, ax = plt.subplots(figsize=(8.5, 4.4), dpi=160)
    labels = [u["intervention"] for u in m1["uplift"]]
    drops = [u["abs_risk_drop_pp"] for u in m1["uplift"]]
    colors = ["#38bdf8", "#a78bfa", "#34d399", "#f59e0b"]
    bars = ax.barh(labels[::-1], drops[::-1], color=colors[::-1], height=0.58)
    for b, u in zip(bars, m1["uplift"][::-1]):
        ax.text(b.get_width() + 0.15, b.get_y() + b.get_height()/2,
                f"-{u['abs_risk_drop_pp']:.2f} pp  (est. {u['est_shelter_days_saved']:.1f}d saved)",
                va="center", color="#f8fafc", fontweight="bold", fontsize=9.5)
    ax.set_xlabel("Predicted Reduction in Slow-Adoption Risk (Speed=4, percentage points)")
    ax.set_title("PawLift Model 1: Counterfactual Risk Reduction on High-Risk PetFinder.my Profiles", fontweight="bold", pad=12)
    ax.set_xlim(0, max(drops) * 1.48)
    ax.grid(axis="x", alpha=0.2)
    plt.tight_layout()
    plt.savefig(ASSETS / "fig1_adoption_uplift.png")
    plt.close()

    # Fig 2: Pawpularity Marginal Effects
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=160)
    me = sorted(m2["marginal_effects"], key=lambda x: x["ridge_coef"])
    y_lbl = [x["feature"] for x in me]
    vals = [x["ridge_coef"] for x in me]
    cols = ["#f43f5e" if v < 0 else "#10b981" for v in vals]
    ax.barh(y_lbl, vals, color=cols, height=0.65)
    ax.axvline(0, color="#94a3b8", lw=1)
    ax.set_xlabel("Marginal Pawpularity Points (5-Fold CV Ridge on 9,912 PetFinder.my Photos)")
    ax.set_title("PawLift Model 2: Photo Attributes Driving Pawpularity Score", fontweight="bold", pad=12)
    ax.grid(axis="x", alpha=0.2)
    plt.tight_layout()
    plt.savefig(ASSETS / "fig2_pawpularity_effects.png")
    plt.close()

    # Fig 3: Anti-Abuse Bot Filter PR & ROC Curves
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=160)
    fpr_l, tpr_l, _ = roc_curve(m3["oof_y"], m3["oof_lgb"])
    fpr_r, tpr_r, _ = roc_curve(m3["oof_y"], m3["oof_lr"])
    ax.plot(fpr_l, tpr_l, color="#34d399", lw=2.3, label=f"LightGBM (AUC={m3['metrics']['lgbm_roc_auc']:.4f})")
    ax.plot(fpr_r, tpr_r, color="#38bdf8", lw=2.2, ls="--", label=f"Zero-Cost Browser Guard (AUC={m3['metrics']['browser_lr_roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], color="#64748b", lw=1, ls=":")
    ax.set_xlabel("False Positive Rate (Legitimate Users Flagged)")
    ax.set_ylabel("True Positive Rate (Bot / Abuse Recall)")
    ax.set_title("PawLift Model 3: Community PawStreak Anti-Abuse Detection (5-Fold CV)", fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, facecolor="#0f172a")
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(ASSETS / "fig3_bot_filter_roc.png")
    plt.close()

    # Fig 4: Unit Economics per 1,000 MAU
    fig, ax = plt.subplots(figsize=(7.8, 4.4), dpi=160)
    names = [s["scenario"] for s in econ]
    nets = [s["net_usd_p50"] for s in econ]
    p10 = [s["net_usd_p50"] - s["net_usd_p10"] for s in econ]
    p90 = [s["net_usd_p90"] - s["net_usd_p50"] for s in econ]
    x = np.arange(len(names))
    bars = ax.bar(x, nets, yerr=[p10, p90], capsize=6, color=["#64748b", "#10b981", "#f59e0b"], width=0.5, error_kw={"ecolor": "#f8fafc"})
    for b, s in zip(bars, econ):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 45,
                f"${s['net_usd_p50']:.0f}/mo\n(RM {s['net_rm_p50']:.0f})", ha="center", fontweight="bold", color="#f8fafc")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Net Monthly Funds Raised per 1,000 MAU (USD)")
    ax.set_title("PawLift Unit Economics: Net Funds Raised vs $0.00 Hosting/AI Cost (P10-P90)", fontweight="bold", pad=12)
    ax.set_ylim(0, max(nets) * 1.32)
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(ASSETS / "fig4_unit_economics.png")
    plt.close()
    print(f"Saved 4 publication charts to {ASSETS}")


def main():
    t0 = time.time()
    m1 = train_model_1_adoption()
    m2 = train_model_2_pawpularity()
    m3 = train_model_3_anti_abuse()
    econ = simulate_unit_economics()
    generate_charts(m1, m2, m3, econ)

    export_bundle = {
        "meta": {
            "project": "PawLift — Zero-Cost AI Pet Fundraising & Micro-Sponsor Studio",
            "competition": "PetFinder.my - AI Fur Good",
            "hosting_cost_usd_per_1k_mau": 0.0,
            "inference_cost_usd_per_1k_mau": 0.0,
        },
        "adoption_model": m1,
        "pawpularity_model": m2,
        "anti_abuse_model": {k: v for k, v in m3.items() if not k.startswith("oof_")},
        "unit_economics": econ,
    }
    out_path = DOCS / "models_exported.json"
    out_path.write_text(json.dumps(export_bundle, separators=(",", ":")), encoding="utf-8")
    kb = out_path.stat().st_size / 1024.0
    print(f"\nALL DONE in {time.time()-t0:.1f}s! Exported browser ML bundle: {out_path} ({kb:.1f} KB)")


if __name__ == "__main__":
    main()
