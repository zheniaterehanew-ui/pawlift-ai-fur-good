# PawLift — Zero-Cost AI Pet Fundraising, Adoption Uplift & PawCard Studio for PetFinder.my

**Live Interactive Web App (`$0.00/mo` static hosting & client-side ML):** https://zheniaterehanew-ui.github.io/pawlift-ai-fur-good/

Built for the **PetFinder.my — AI Fur Good (`$50,000` Kaggle Research Hackathon)**, targeting the **Main Track**, **Budget Deployment Award**, **Premium Feature Award**, and **Community Engagement Award**.

## Architecture & Zero-Cost Edge ML
- **Model 1 — Slow-Adoption Risk (`Speed=4`) & Counterfactual Uplift Engine (`14,993` real PetFinder.my profiles):**
  - 5-Fold **`GroupKFold` by `RescuerID` (`5,595` rescuers)** — zero rescuer leakage.
  - **40-tree depth-4 LightGBM** exported directly into a **`29.6 KB` JSON bundle** (`docs/models_exported.json`) executed natively in browser JS (`<0.5 ms` latency, `max |Δp| = 0.0000127` vs Python LightGBM).
  - Outperforms both Logistic Regression (`0.7184`) and an unconstrained 350-tree LightGBM (`0.7323`) with **`ROC-AUC = 0.7328`**, **`PR-AUC = 0.5095`**, **`Brier = 0.1743`**.
- **Model 2 — Photo Pawpularity Coach + HTML5 Canvas Computer Vision (`9,912` real PetFinder.my photos):**
  - 5-Fold Stratified CV Ridge + visual interaction terms (`Blur = -3.61 pts`, `Group = +3.29`, `Face = +2.00`, `Near = +1.90`), fused with real client-side **Laplacian sharpness, exposure & color saturation** pixel analysis.
  - Powers **PawCard Pro Studio (`RM 9 / $2`)** — instant downloadable collectible pet portraits & shelter QR adoption posters.
- **Model 3 — PawStreak Community Anti-Abuse & Bot Guard (`12,000` documented synthetic events incl. 15% hard-negative volunteers):**
  - 5-Fold Stratified CV **`ROC-AUC = 0.9929`**, **`PR-AUC = 0.9677`**, **`2.85%` FPR at `95%` bot recall**, ensuring corporate pet-brand matching grants fund verified human community impact.

## Unit Economics (4,000-Trial Monte Carlo per 1,000 MAU / Month)
| Scenario | Gross / 1K MAU | Net Raised (USD) | Net Raised (RM) | Hosting + AI Cost | Net Margin |
|---|---:|---:|---:|---:|---:|
| Conservative | $385.00 | $369.73 | RM 1,682 | **$0.00** | 96.0% |
| **Base Case** | **$845.50** | **$814.08** | **RM 3,704** | **$0.00** | **96.3%** |
| Optimistic | $1,525.62 | $1,472.41 | RM 6,699 | **$0.00** | 96.5% |

## License
Code is licensed under the **MIT License** (`LICENSE`). Documentation and writeup materials are licensed under **CC BY 4.0**.
