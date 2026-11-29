# Santé — Smart Hospital Capacity & Capital Decision Intelligence
**10Alytics Global Hackathon 2026 | Team 217**

- **Live Web Application:** [https://antemperor.github.io/sante-health/](https://antemperor.github.io/sante-health/)
- **Source Repository:** [https://github.com/AntEmperor/sante-health](https://github.com/AntEmperor/sante-health)

---

## 1. Executive Summary & Problem Statement
When hospitals experience full ICUs, exhausted staff, and multi-month surgical waitlists, the default leadership reflex is to request millions of dollars in capital expenditure (CapEx) to construct new wards. Across 32 analyzed health systems in 2024, **23 of 32 countries (71.9%)** remain in active operational distress—yet most of those bottlenecks stem from slow patient discharges and nursing vacancies rather than a true lack of physical concrete.

**Santé** (*"Health"*) is a **Recover-Before-Invest Decision Copilot** for hospital executives and Ministries of Health. Before committing capital to new construction, Santé audits how many "virtual beds" are trapped inside avoidable length-of-stay delays, prioritizes high-ROI operational and workforce interventions under a strict budget cap, and stress-tests ward resilience against future epidemic surges.

---

## 2. Two-Tier Decoupled Architecture
Santé separates statistical model calibration from real-time edge inference so hospital planners get sub-millisecond simulations with zero backend latency:

1. **Stage 1 — Econometric & ML Calibration (`Python`):**
   - Estimates a **Two-Way Fixed-Effects (TWFE) Panel Model** across **1,484 Q4 hospital-system observations** (32 countries, 2018 Q1 – 2024 Q4) with country-clustered standard errors.
   - Calibrates a pre-pandemic **Structural Average Length of Stay (ALOS) Benchmark** ($R^2 = 0.822$) to separate unavoidable clinical acuity from discharge friction.
   - Audits cross-country machine learning transferability using leakage-free `GroupKFold` validation, proving why country-fixed-effects causal parameters outperform pooled black-box trees.
2. **Stage 2 — Zero-Dependency Edge Decision Copilot (`index.html` / `copilot_app.html`):**
   - Compiles the calibrated TWFE elasticities and 32-country baselines (`app_data.json`) into a self-contained browser application.
   - Enables custom hospital planning, 32-country benchmarking, +12% surge stress-testing, and one-click executive board memo generation.

---

## 3. Empirical Findings & Causal Elasticities

| Causal Pathway / Model Benchmark | Estimated Effect | Statistical Proof | Operational Takeaway |
| :--- | :---: | :---: | :--- |
| **Nurse Vacancy (%) $\rightarrow$ Burnout Score** | **+0.760 pts / 1%** | $p < 0.0001$ | Filling empty roles cuts staff exhaustion before hiring net-new posts. |
| **Hospital Beds / 1k $\rightarrow$ ICU Occupancy** | **-2.997 pp / bed** | $p = 0.0010$ | Applies equally to virtual beds unlocked via faster discharges or new builds. |
| **Nurses / 1k Pop $\rightarrow$ Elective Wait** | **-0.432 wks / nurse** | $p = 0.0428$ | Bedside and perioperative nurse density directly clears surgical backlogs. |
| **Nurse Vacancy (%) $\rightarrow$ Elective Wait** | **+0.094 wks / 1%** | $p = 0.0182$ | Unfilled nursing lines stall operating theater throughput. |
| **Pre-Pandemic Structural ALOS Model** | **$R^2 = 0.822$** | Country & Quarter FE | Isolates excess inpatient days (`Actual ALOS - Expected ALOS`). |
| **Lagged Vacancy ($t-1$) $\rightarrow$ OSI ($t$)** | $+0.090$ | $p = 0.1574$ (Null) | Retained transparently; contemporaneous strain drives immediate pressure. |
| **Random Forest Generalization Audit** | $R^2: 0.523 \rightarrow 0.193$ | Within vs. `GroupKFold` | Unseen-country MAE rises from `3.45` to `4.69`, justifying causal FE design. |

### 2024 Decision Regime Classification (32 Countries)
- **RECOVER (15 countries | 46.9%):** Adequate physical beds/nurses, but high vacancies, burnout, and discharge delays choke capacity.
- **INVEST (8 countries | 25.0%):** Lean length of stay alongside low beds/nurses per capita—confirming genuine structural CapEx need.
- **STABILIZE (4 countries | 12.5%):** Moderate strain requiring workflow and retention balancing.
- **MAINTAIN (3 countries | 9.4%):** Balanced structural supply and realized operational strain.
- **EXPAND ACCESS (2 countries | 6.2%):** Capacity headroom available to accelerate elective backlog clearance.

### Environmental & Sustainability Co-Benefits
Every avoidable inpatient bed-day eliminated through Phase 1 discharge recovery saves **\$0.65M in avoided construction CapEx per virtual bed unlocked**, **1.5 kg of clinical waste**, and **55 kWh of hospital electricity**.

---

## 4. Repository Structure

```text
sante-health/
├── index.html                        # Production Santé web app (GitHub Pages entry)
├── copilot_app.html                  # Standalone copilot application source
├── app_data.json                     # Calibrated 32-country panel & regime payload
├── team217_country_summary_2024.csv  # 2024 country-level benchmark & regime export
├── fig1_acute_shock.png              # Acute pandemic ICU surge & ED 4-hr divergence
├── fig2_workforce_backlog.png        # Nursing vacancies, burnout & surgical waitlists
├── fig3_regime_matrix.png            # Structural supply vs. operational strain regimes
├── fig4_sustainability.png           # Excess ALOS & waste/electricity co-benefits
├── fig5_disease_trends.png           # Longitudinal inpatient utilization trends (2018–2024)
└── README.md                         # Project documentation & methodology
5. Running Locally
No backend server or package installation is required to run the decision copilot:

Clone the repository: git clone [https://github.com/AntEmperor/sante-health.git](https://github.com/AntEmperor/sante-health.git)

Open index.html in any modern web browser (or serve via python -m http.server 8000).

Built by Team 217 — 10Alytics Global Hackathon 2026
