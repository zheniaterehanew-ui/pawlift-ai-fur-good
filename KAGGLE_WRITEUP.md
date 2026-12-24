# PawLift: Zero-Cost Client-Side AI Fundraising, Uplift Triage & PawCard Studio for PetFinder.my

**Live Public App (`$0.00/mo` static hosting & browser ML):** https://zheniaterehanew-ui.github.io/pawlift-ai-fur-good/  
**Public Source Repository (MIT License):** https://github.com/zheniaterehanew-ui/pawlift-ai-fur-good  
**Attached Public Kaggle Notebook:** `pawlift-ai-fur-good` (reproduces all 3 models, 5-fold CV benchmarks, counterfactual uplift, and Monte Carlo unit economics end-to-end).

---

## 1. The Problem: High-Risk Shelter Pets Drain Budgets — and Cloud AI Drains Fundraising Margins
Across **14,993 real PetFinder.my listings**, **28.0% (`4,197` pets)** remain unadopted after 100 days (`AdoptionSpeed = 4`). Those long-stay animals absorb a disproportionate share of Malaysian shelter food, boarding, and veterinary budgets. Meanwhile, conventional "AI fundraising" apps rely on expensive LLM/vision APIs and always-on GPU servers that silently consume `$150–$600/month` in cloud burn—eating directly into charitable donations.

**PawLift** solves both problems simultaneously: it delivers a **100% client-side, zero-server-cost AI fundraising system** that runs trained LightGBM decision trees, Pawpularity regression, HTML5 Canvas computer vision, and anti-abuse fraud detection **directly inside the user's browser (`29.6 KB` total model bundle, `$0.00` monthly cloud/AI cost)**—leaving **96.3% of gross revenue** ring-fenced for PetFinder.my shelters and rescuers.

---

## 2. Who Pays, Why They Pay & How Funds Reach PetFinder.my Shelters
PawLift combines **three complementary Malaysian-first (RM / USD) funding channels**, each integrated with transparent simulated payment & disbursement hooks (`FPX Online Banking`, `Touch 'n Go eWallet`, `Stripe Sandbox`) showing exact ring-fenced allocation before checkout:

1. **Premium Feature — *PawCard Pro Studio* (`RM 9 / $2.00` one-time):** Everyday pet owners upload any photo of their own dog or cat (processed 100% privately on-device—images never leave the browser). PawLift scores photo quality via real HTML5 Canvas Laplacian sharpness + our trained PetFinder.my Pawpularity model, and renders a printable collectible **"PawCard" portrait / emergency shelter QR tag PNG** (`600×800`) across curated themes (Emerald Vet-Verified, Golden Rescue, Malaysian Batik Sunset). Pet owners happily pay RM 9 for a shareable portrait of their pet knowing **96%+ net proceeds** fund PetFinder.my rescues.
2. **Targeted Donor Micro-Sponsorship — *Rescue Boost Vouchers* (`RM 10–45 / $2.20–$9.80`):** Donors browse real high-risk (`Speed=4`) shelter profiles ranked by our live browser LightGBM model. Instead of a vague "donate RM 50" button, donors see **exact model-predicted counterfactual risk reduction** (e.g. funding a volunteer photo refresh drops predicted slow-adoption risk from `45.2%` to `40.7%`, plus an optional `RM 35` vaccine/deworm shelter voucher). Funds settle directly into ring-fenced shelter vet/photo reimbursement ledgers administered by PetFinder.my.
3. **Bot-Filtered Corporate Matching — *PawStreak Community Multiplier* (`RM 4.50–6.80 / $1.00–$1.50` brand match):** Pet lovers complete weekly verified rescue actions (sharing high-risk profiles with >15s genuine visitor dwell, or contributing crisp shelter photo upgrades). Corporate pet-food sponsors match verified streaks **only after our real-time anti-abuse classifier clears the session**, preventing click-farms and Sybil rings from draining sponsor budgets.

---

## 3. Data Science & Rigorous Out-of-Fold Validation
Every model in PawLift is trained cleanly in our attached Kaggle Notebook with zero leakage and exported directly into `docs/models_exported.json`:

### Model 1 — Slow-Adoption Risk (`Speed=4`) & Counterfactual Uplift (`14,993` Real PetFinder.my Profiles)
Because individual rescuers upload dozens of pets in similar styles, random K-Fold leaks rescuer identity. We therefore evaluate strictly using **5-Fold `GroupKFold` grouped by `RescuerID` (`5,595` unique rescuers)** on 34 deterministic tabular + bio-NLP features (reproduced identically in JavaScript with zero tokenizer dependencies):

| Model Architecture | Validation Scheme | ROC-AUC | PR-AUC | Brier Score | Hosting / AI Cost |
|---|---|---:|---:|---:|---|
| **Compact Browser GBDT (`40` trees, depth `4`)** | 5-Fold `GroupKFold(RescuerID)` | **0.7328** | **0.5095** | **0.1743** | **`$0.00` (`29.6 KB` JSON)** |
| Full LightGBM (`350` trees, `31` leaves) | 5-Fold `GroupKFold(RescuerID)` | 0.7323 | 0.4985 | 0.1749 | Server-side |
| Logistic Regression Baseline | 5-Fold `GroupKFold(RescuerID)` | 0.7184 | 0.4855 | 0.1782 | `$0.00` |

*Ordinal `AdoptionSpeed` (0–4) LightGBM QWK = `0.3429`.* Our shallow 40-tree browser ensemble **outperforms** the deeper 350-tree model on unseen rescuers by avoiding rescuer-specific overfitting, executes in **`<0.5 ms`** in any mobile browser, and passes an automated **200-row exact Python ↔ JavaScript parity test (`max |p_lgb - p_js| = 0.0000127`)**.

**Counterfactual Uplift on All `4,619` High-Risk Profiles (`OOF P(Speed=4) ≥ 35%`):**
- **Photo Pack Upgrade (`5+` clear photos):** `45.2% → 40.7%` (**`-4.55 pp` / `-10.1%` relative risk drop**)
- **Zero-Cost AI Bio Polish + Real Name + Warmth Keywords:** `45.2% → 40.7%` (**`-4.46 pp` / `-9.9%` relative risk drop**)
- **Full Rescue Boost Pack (`Photo + Bio + Vet`):** `45.2% → 36.8%` (**`-8.44 pp` / `-18.7%` relative risk drop**)

*Causal Transparency Note:* Raw `Vaccinated + Dewormed` flags show only `-0.27 pp` observational shift because pets remaining longer in shelters accrue vaccinations while waiting (classic length-of-stay confounding). Rather than overclaiming causal adoption speedup from medical care alone, PawLift pairs high-leverage **Photo + Bio interventions** with **Vet Vouchers** framed honestly as direct shelter medical cost relief (`RM 35` offsets real clinic expenses).

### Model 2 — Photo Pawpularity Coach + Browser Pixel CV (`9,912` Real PetFinder.my Photos)
Using 5-Fold Stratified CV Ridge regression with domain interaction terms across all `9,912` PetFinder.my Pawpularity records, we quantify exact marginal attribute impacts: **`Blur` imposes the steepest penalty (`-3.61` pts)**, whereas **`Group` (`+3.29`)**, **`Face` (`+2.00`)**, **`Near` (`+1.90`)**, and **`Accessory` (`+1.10`)** lift appeal. Because binary metadata alone explains only a modest slice of variance (`CV RMSE 20.579` vs `20.591` mean baseline), PawLift fuses Model 2 with **zero-cost client-side HTML5 Canvas Computer Vision**—computing real 3×3 **Laplacian variance sharpness**, exposure luminance balance, and HSV color saturation directly on uploaded pixels to give instant, actionable retake guidance.

### Model 3 — Community PawStreak Anti-Abuse & Bot Guard (`12,000` Documented Synthetic Events)
To protect corporate sponsor matching pools without falsely blocking active shelter volunteers, we benchmarked a **12,000-event documented synthetic ledger** containing 85% normal users (including **15% hard-negative heavy shelter volunteers**) and 15% adversarial traffic across 4 attack classes (click-farm bursts, duplicate image-hash spam, Sybil referral rings, and stealth low-dwell bounce scripts). Across 5-Fold Stratified CV, LightGBM achieves **`ROC-AUC 0.9966` (`PR-AUC 0.9836`)** while our `<1 KB` zero-cost browser logistic guard achieves **`ROC-AUC 0.9929` (`PR-AUC 0.9677`)** with **`2.85%` FPR at `95%` bot recall**—routing borderline volunteer sessions to soft review rather than hard bans.

---

## 4. Operating Cost & Margin: `$0.00 / 1,000 MAU` vs Projected Funds Raised
Because PawLift serves static HTML/CSS/JS + a `29.6 KB` model bundle over GitHub Pages / Cloudflare Pages and executes 100% of ML inference and image processing on users' own devices, **marginal cloud and AI inference cost is literally `$0.00`** from `1,000` to `50,000+` MAU (optional custom domain + lightweight webhook reconciliation at scale adds `<$0.50 / 1,000 MAU`).

Running a **4,000-trial Monte Carlo cohort simulation per `1,000 Monthly Active Users (MAU)`** across our three revenue streams (PawCard Pro RM 9 conversion `3.5%–10%`, Rescue Boost conversion `2.2%–6.8%`, bot-filtered Sponsor Streak participation `20%–45%`):

| Scenario (per `1,000 MAU / month`) | Gross Raised | Payment Fees | Cloud + AI Cost | **Net Raised (USD)** | **Net Raised (RM)** | **Net Margin** |
|---|---:|---:|---:|---:|---:|---:|
| Conservative | $385.00 | $15.27 | **$0.00** | **$369.73** *(P10–P90: $324–$416)* | **RM 1,682** | **96.0%** |
| **Base Case** | **$845.50** | **$31.42** | **$0.00** | **$814.08** *(P10–P90: $739–$889)* | **RM 3,704** | **96.3%** |
| Optimistic | $1,525.62 | $53.21 | **$0.00** | **$1,472.41** *(P10–P90: $1,367–$1,583)* | **RM 6,699** | **96.5%** |

At a realistic PetFinder.my deployment of **`5,000 MAU`**, PawLift's Base Case generates **`~$4,070/month` (`~RM 18,520/month`)** in net shelter funding with **`$0.00`** in GPU/API bills.

---

## 5. Production Deployment & Open-Source Delivery
- **Live Zero-Login Demo:** https://zheniaterehanew-ui.github.io/pawlift-ai-fur-good/ (all 4 tabs live: Rescue Boost Triage on 12 real PetFinder.my profiles + custom intake scorer, PawCard Pro Studio with real photo upload & Canvas CV + PNG download, Anti-Abuse Guard simulator, and Interactive MAU Scale Calculator).
- **Zero PetFinder.my Scraping & Zero PII:** Trained strictly on Kaggle's official starter datasets; user-uploaded pet photos stay 100% on-device.
- **Open License:** MIT Code + CC BY 4.0 Writeup, ready for PetFinder.my to embed directly as a lightweight static micro-app or iframe widget in under 10 minutes.
