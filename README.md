# Santé — Healthcare Capacity & Resource Intelligence Platform
**10Alytics Global Hackathon 2026 | Track 1 (Healthcare & SDG 12) | Matched Team 217**
- **Team Members:** Chukwuerike Charles Anara (Team Lead), Richard Ifeanyi Goddy, Treasure Chinemerem Ejike

- **Live Deployed Application:** https://antemperor.github.io/sante-health/
- **Companion Data-Engineering & FastAPI Query Module:** https://github.com/WRICHY01/health_project
- **Demo Video:** https://drive.google.com/file/d/1DiMn3UeW2S8zoIZAYs9AH8lK_iWfcw2x/view?usp=drive_link

## 1. Problem Statement & Alignment with Hackathon Theme
Under the theme **"Expanding Production in the Face of Environmental Responsibility"**, Track 1 asks how healthcare providers can expand patient capacity and resource availability while reducing wastage, unnecessary procurement, and environmental impact.

Auditing **5,936 region-quarter records across 212 regional health networks in 32 countries (2018 Q1–2024 Q4)** and **1,484 Q4 workforce surveys**, Santé demonstrates that acute bottlenecks are driven primarily by nursing vacancies and ward exit block rather than physical bed scarcity alone—meaning nurse retention and Little's Law discharge optimization release capacity faster, cheaper, and without the embodied carbon, electricity (`55 kWh/bed-day`), and clinical waste (`1.5 kg/bed-day`) of premature greenfield ward construction.

## 2. Architecture & Repository Structure
- `pipeline.py` — Data integration, population-weighted aggregation, fixed-effects panel regressions, structural ALOS benchmarking, and publication chart generation (`fig1`–`fig5`).
- `index.html` / `copilot_app.html` — Four-tab interactive web platform hosted on GitHub Pages:
  1. **Executive Board Report:** Headline KPIs, 5 empirical findings, Capital Allocation Decision Matrix (`$26.0M` greenfield CapEx vs. `$3.40M/yr` retention), Critical Vacancy Watchlist (`>=10%`), Supporting Evidence Tables A–D, and Method Notes.
  2. **Research & Charts:** Econometric slopes, recovery trajectories, and WHO regional chronic-disease distributions.
  3. **Country Comparison (32):** Orthogonal scoring across **Infrastructure**, **Operational Flow**, and **Workforce Pressure**.
  4. **Hospital Planner & Trade-Off Engine:** Facility simulator with Little's Law scenario capacity release, explicit investment rejection rationales, environmental co-benefits, and a 4-shock **Intervention Robustness Test**.
- `app_data.json` & `team217_country_summary_2024.csv` — Processed 2024 country-level analytical outputs.

## 3. Local Reproduction & Deployment
1. Install Python dependencies: `pip install pandas numpy matplotlib statsmodels scikit-learn`
2. Run `python pipeline.py` to regenerate charts and `app_data.json`.
3. Open `index.html` locally or deploy directly via **GitHub Pages** (`main` branch root).

## 4. Methodological Disclosure
All empirical findings derive from the 10Alytics Track 1 synthetic benchmark dataset. External planning benchmarks (`$0.65M/bed`, `$85,000/yr` nurse compensation, `1.5 kg/bed-day` waste, `55 kWh/bed-day` electricity) are explicitly separated from dataset columns and modeled as scenario projections.
