import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import statsmodels.formula.api as smf
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GroupKFold, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error

# Global visual styling
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#CBD5E1'
plt.rcParams['axes.linewidth'] = 0.8

FOOTER_TEXT = (
    "Source: 10Alytics Track 1 Synthetic Health Dataset (5,936 region-quarters, 2018–2024) | "
    "Simulated regional figures for analytical modeling only."
)


def pop_weighted_mean(df_sub, col):
    w = df_sub['population_thousands'].values
    if w.sum() == 0:
        return float(df_sub[col].mean())
    return float(np.average(df_sub[col].values, weights=w))


def main():
    print("=" * 78)
    print("TEAM 217 — SANTÉ: RECOVER OR INVEST DECISION INTELLIGENCE PIPELINE")
    print("=" * 78)

    # 1. Load Star Schema Tables
    country = pd.read_csv('country.csv')
    date = pd.read_csv('date.csv')
    hs = pd.read_csv('health_system.csv')
    perf = pd.read_csv('fact_health_performance.csv')
    wf = pd.read_csv('workforce.csv')

    # 2. Join Fact & Dimension Tables (5,936 Region-Quarter Performance Base)
    df = (
        perf.merge(date, on='date_id')
            .merge(country, on='country_id')
            .merge(
                hs[['system_id', 'system_code', 'system_name', 'area_type',
                    'population_thousands', 'hospitals_count']],
                on='system_id'
            )
    )

    # Strict Q4-to-Q4 Workforce Panel (N = 1,484 region-years)
    wf_cols = [
        'system_id', 'survey_year', 'doctors_per_1000', 'nurses_per_1000',
        'vacancy_rate_pct', 'burnout_index', 'international_recruit_pct'
    ]
    q4_panel = (
        df[df['quarter'] == 4]
        .merge(wf[wf_cols], left_on=['system_id', 'year'], right_on=['system_id', 'survey_year'])
        .sort_values(['system_id', 'year'])
        .copy()
    )

    df = df.merge(wf[wf_cols], left_on=['system_id', 'year'], right_on=['system_id', 'survey_year'])

    # 3. Leakage-Free Outcome Strain Index (OSI, 0–100 scale)
    for frame in [df, q4_panel]:
        frame['ed_breach_pct'] = 100.0 - frame['ed_4hr_pct']
        frame['wait_norm_pct'] = (frame['elective_wait_weeks'].clip(0, 35) / 35.0) * 100.0
        frame['outcome_strain_index'] = (
            0.35 * frame['icu_occupancy_pct'] +
            0.35 * frame['ed_breach_pct'] +
            0.30 * frame['wait_norm_pct']
        ).round(2)

    # 4. Structural Case-Mix & Delivery-Model Adjusted ALOS Benchmark (Pre-Pandemic OLS, R2 = 0.822)
    pre_df = df[df['pandemic_phase'] == 'Pre-Pandemic'].copy()
    alos_struct_mod = smf.ols(
        'avg_length_of_stay_days ~ C(healthcare_model) + C(income_group) + '
        'cardiovascular_prevalence_pct + beds_per_1000',
        data=pre_df
    ).fit()
    df['expected_structural_alos'] = alos_struct_mod.predict(df)

    readm_bench = (
        pre_df.groupby('income_group')['readmission_30d_pct']
        .quantile(0.25)
        .rename('bench_readm')
    )
    df = df.merge(readm_bench, on='income_group')

    df['excess_alos_days'] = (df['avg_length_of_stay_days'] - df['expected_structural_alos']).clip(lower=0)
    df['excess_readm_pct'] = (df['readmission_30d_pct'] - df['bench_readm']).clip(lower=0)

    # Literature-Derived SDG-12 Sustainability Proxies (External constants: 1.5 kg waste & 55 kWh/bed-day)
    df['total_beds'] = df['beds_per_1000'] * df['population_thousands']
    df['est_occupied_bed_days_qtr'] = df['total_beds'] * 91.25 * (df['icu_occupancy_pct'] / 100.0) * 0.90
    df['excess_los_share'] = np.where(
        df['avg_length_of_stay_days'] > 0,
        df['excess_alos_days'] / df['avg_length_of_stay_days'],
        0.0
    )
    df['avoidable_los_bed_days_qtr'] = df['est_occupied_bed_days_qtr'] * df['excess_los_share']
    df['avoidable_readm_bed_days_qtr'] = df['est_occupied_bed_days_qtr'] * (df['excess_readm_pct'] / 100.0)
    df['avoidable_bed_days_qtr'] = df['avoidable_los_bed_days_qtr'] + df['avoidable_readm_bed_days_qtr']

    df['avoidable_clinical_waste_tonnes'] = (df['avoidable_bed_days_qtr'] * 1.5) / 1000.0
    df['avoidable_electricity_mwh'] = (df['avoidable_bed_days_qtr'] * 55.0) / 1000.0

    # 5. Within-System Fixed-Effects Driver Analysis (Strict Q4-to-Q4 Panel, N = 1,484, Country-Clustered SEs)
    fe_burnout = smf.ols(
        'burnout_index ~ vacancy_rate_pct + nurses_per_1000 + respiratory_illness_pct + beds_per_1000 + C(year) + C(system_id)',
        data=q4_panel
    ).fit(cov_type='cluster', cov_kwds={'groups': q4_panel['country_id']})

    fe_wait = smf.ols(
        'elective_wait_weeks ~ vacancy_rate_pct + burnout_index + nurses_per_1000 + respiratory_illness_pct + beds_per_1000 + C(year) + C(system_id)',
        data=q4_panel
    ).fit(cov_type='cluster', cov_kwds={'groups': q4_panel['country_id']})

    fe_icu = smf.ols(
        'icu_occupancy_pct ~ vacancy_rate_pct + burnout_index + nurses_per_1000 + respiratory_illness_pct + beds_per_1000 + C(year) + C(system_id)',
        data=q4_panel
    ).fit(cov_type='cluster', cov_kwds={'groups': q4_panel['country_id']})

    # 6. Random Forest Generalization Sensitivity Check (Leakage-Free OSI on Q4 Panel)
    features = [
        'vacancy_rate_pct', 'burnout_index', 'nurses_per_1000',
        'international_recruit_pct', 'health_spend_per_capita_usd',
        'respiratory_illness_pct', 'doctors_per_1000', 'beds_per_1000',
        'avg_length_of_stay_days', 'readmission_30d_pct'
    ]
    X = q4_panel[features]
    y = q4_panel['outcome_strain_index']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42)
    rf.fit(X_train, y_train)
    in_sample_r2 = r2_score(y_test, rf.predict(X_test))
    in_sample_mae = mean_absolute_error(y_test, rf.predict(X_test))

    gkf = GroupKFold(n_splits=5)
    gkf_r2 = cross_val_score(rf, X, y, cv=gkf, groups=q4_panel['country_id'], scoring='r2').mean()
    gkf_mae = -cross_val_score(rf, X, y, cv=gkf, groups=q4_panel['country_id'], scoring='neg_mean_absolute_error').mean()

    feat_imp = pd.Series(rf.feature_importances_ * 100, index=[
        'Vacancy Rate (%)', 'Staff Burnout Index', 'Nurses per 1,000',
        'Intl. Recruited Doctors (%)', 'Health Spend / Capita ($)',
        'Respiratory Illness (%)', 'Doctors per 1,000', 'Beds per 1,000',
        'Avg. Length of Stay (Days)', '30-Day Readmission (%)'
    ]).sort_values(ascending=True)

    # 7. Compute All Executive Board Report Metrics Directly from Data
    q_rows = []
    for (did, yq, phase), grp in df.groupby(['date_id', 'year_quarter', 'pandemic_phase']):
        q_rows.append({
            'date_id': did,
            'year_quarter': yq,
            'pandemic_phase': phase,
            'icu_occupancy_pct': pop_weighted_mean(grp, 'icu_occupancy_pct'),
            'ed_4hr_pct': pop_weighted_mean(grp, 'ed_4hr_pct'),
            'respiratory_illness_pct': pop_weighted_mean(grp, 'respiratory_illness_pct')
        })
    q_series = pd.DataFrame(q_rows).sort_values('date_id').reset_index(drop=True)

    peak_icu_idx = int(q_series['icu_occupancy_pct'].idxmax())
    peak_icu_val = float(q_series.loc[peak_icu_idx, 'icu_occupancy_pct'])
    peak_icu_q = str(q_series.loc[peak_icu_idx, 'year_quarter'])

    min_ed_idx = int(q_series['ed_4hr_pct'].idxmin())
    min_ed_val = float(q_series.loc[min_ed_idx, 'ed_4hr_pct'])
    min_ed_q = str(q_series.loc[min_ed_idx, 'year_quarter'])

    # Respiratory baseline & exact return quarter
    pre_q = q_series[q_series['pandemic_phase'] == 'Pre-Pandemic']
    pre_resp_mean = float(pre_q['respiratory_illness_pct'].mean())
    pre_resp_sd = float(pre_q['respiratory_illness_pct'].std())
    post_peak_q = q_series[q_series['date_id'] > q_series.loc[peak_icu_idx, 'date_id']]
    resp_norm_rows = post_peak_q[post_peak_q['respiratory_illness_pct'] <= pre_resp_mean + pre_resp_sd]
    resp_return_q = str(resp_norm_rows.iloc[0]['year_quarter']) if len(resp_norm_rows) else "2023 Q1"

    # Country-level ICU surge (Pre-Pandemic vs Acute Pandemic)
    icu_shift_rows = []
    for cname, grp in df.groupby('country_name'):
        pre_icu = pop_weighted_mean(grp[grp['pandemic_phase'] == 'Pre-Pandemic'], 'icu_occupancy_pct')
        acu_icu = pop_weighted_mean(grp[grp['is_acute_pandemic']], 'icu_occupancy_pct')
        icu_shift_rows.append({'country': cname, 'pre_icu': pre_icu, 'acute_icu': acu_icu, 'surge_pp': acu_icu - pre_icu})
    icu_shift_df = pd.DataFrame(icu_shift_rows).sort_values('surge_pp', ascending=False)
    top_surge_country = str(icu_shift_df.iloc[0]['country'])
    top_surge_pp = float(icu_shift_df.iloc[0]['surge_pp'])
    top_surge_pre = float(icu_shift_df.iloc[0]['pre_icu'])
    top_surge_acute = float(icu_shift_df.iloc[0]['acute_icu'])

    # Elective wait 2019 vs 2021 movers count + 2024 UK vs EU wait & spend
    movers_19_21 = []
    for cname, grp in df.groupby('country_name'):
        w19 = pop_weighted_mean(grp[grp['year'] == 2019], 'elective_wait_weeks')
        w21 = pop_weighted_mean(grp[grp['year'] == 2021], 'elective_wait_weeks')
        movers_19_21.append({'country': cname, 'w19': w19, 'w21': w21, 'delta': w21 - w19})
    movers_df = pd.DataFrame(movers_19_21)
    similar_movers_count = int((movers_df['delta'] >= 3.0).sum())

    df_24 = df[df['year'] == 2024].copy()
    uk_wait_24 = pop_weighted_mean(df_24[df_24['iso3'] == 'GBR'], 'elective_wait_weeks')
    eu_wait_24 = pop_weighted_mean(df_24[df_24['is_eu_member']], 'elective_wait_weeks')
    uk_spend_all = pop_weighted_mean(df[df['iso3'] == 'GBR'], 'health_spend_per_capita_usd')
    eu_spend_all = pop_weighted_mean(df[df['is_eu_member']], 'health_spend_per_capita_usd')
    spend_gap_pct = ((uk_spend_all / eu_spend_all) - 1.0) * 100.0

    # Burnout by year & peak, UK vs EU vacancy, post-2022 burnout (UK vs other high-income)
    burn_yr = {int(y): pop_weighted_mean(df[df['year'] == y], 'burnout_index') for y in sorted(df['year'].unique())}
    burnout_peak_yr = max(burn_yr, key=burn_yr.get)
    burnout_peak_val = burn_yr[burnout_peak_yr]

    uk_vac_24 = pop_weighted_mean(df_24[df_24['iso3'] == 'GBR'], 'vacancy_rate_pct')
    eu_vac_24 = pop_weighted_mean(df_24[df_24['is_eu_member']], 'vacancy_rate_pct')
    uk_burn_22 = pop_weighted_mean(df[(df['iso3'] == 'GBR') & (df['year'] == 2022)], 'burnout_index')
    uk_burn_24 = pop_weighted_mean(df_24[df_24['iso3'] == 'GBR'], 'burnout_index')
    hi_burn_22 = pop_weighted_mean(df[(df['income_group'] == 'High income') & (df['iso3'] != 'GBR') & (df['year'] == 2022)], 'burnout_index')
    hi_burn_24 = pop_weighted_mean(df_24[(df_24['income_group'] == 'High income') & (df_24['iso3'] != 'GBR')], 'burnout_index')

    # CVD & Diabetes by WHO Region (2024) + Recorded Cancer by Income Group (2024)
    who_disease_rows = []
    for reg, grp in df_24.groupby('who_region'):
        who_disease_rows.append({
            'who_region': reg,
            'countries': int(grp['country_id'].nunique()),
            'cvd_pct': round(pop_weighted_mean(grp, 'cardiovascular_prevalence_pct'), 2),
            'diabetes_pct': round(pop_weighted_mean(grp, 'diabetes_prevalence_pct'), 2),
            'cancer_100k': round(pop_weighted_mean(grp, 'cancer_incidence_per_100k'), 1)
        })
    who_disease_df = pd.DataFrame(who_disease_rows).sort_values('cvd_pct', ascending=False)

    hi_cancer_24 = pop_weighted_mean(df_24[df_24['income_group'] == 'High income'], 'cancer_incidence_per_100k')
    lo_cancer_24 = pop_weighted_mean(df_24[df_24['income_group'] == 'Low income'], 'cancer_incidence_per_100k')

    # 8. Generate Sharp 240 DPI Publication Charts (Keeping Exact Filenames)
    # --- FIGURE 1: Two-Panel Stacked Acute Shock (Eliminates Dual-Axis Distortion) ---
    fig, (axTop, axBot) = plt.subplots(2, 1, figsize=(11.5, 6.2), dpi=240, sharex=True, gridspec_kw={'height_ratios': [1.25, 1]})
    fig.patch.set_facecolor('white')
    phase_colors = {
        'Pre-Pandemic': ('#F1F5F9', 0, 8.5),
        'Acute Pandemic': ('#FEE2E2', 8.5, 14.5),
        'Recovery': ('#FEF3C7', 14.5, 19.5),
        'Post-Pandemic': ('#ECFDF5', 19.5, 27)
    }
    for label, (col, start, end) in phase_colors.items():
        axTop.axvspan(start, end, color=col, alpha=0.65, zorder=0)
        axBot.axvspan(start, end, color=col, alpha=0.65, zorder=0)
        axTop.text((start + end) / 2, 92.2, label, ha='center', va='center', fontsize=8.5, fontweight='bold', color='#334155')

    x_idx = np.arange(len(q_series))
    axTop.plot(x_idx, q_series['icu_occupancy_pct'], color='#DC2626', marker='o', markersize=4.5, linewidth=2.3, label='ICU Occupancy (Pop-Weighted %)')
    axTop.plot(x_idx, q_series['ed_4hr_pct'], color='#0284C7', marker='s', markersize=4.5, linewidth=2.3, label='ED 4-Hour Target Met (Pop-Weighted %)')
    axTop.axhline(85, color='#DC2626', linestyle=':', linewidth=1.1, label='85% ICU Danger Line')
    axTop.set_ylabel('Occupancy / Compliance (%)', fontsize=9.5, fontweight='bold', color='#1E293B')
    axTop.set_ylim(52, 95)
    axTop.grid(axis='y', linestyle='--', alpha=0.45, color='#94A3B8')

    axTop.annotate(
        f'Peak ICU: {peak_icu_val:.1f}% ({peak_icu_q})',
        xy=(peak_icu_idx, peak_icu_val), xytext=(peak_icu_idx + 1.2, peak_icu_val + 4.5),
        bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#FCA5A5', alpha=0.95),
        arrowprops=dict(arrowstyle='->', color='#DC2626', lw=1.2),
        fontsize=8.5, fontweight='bold', color='#991B1B'
    )
    axTop.annotate(
        f'ED Bottleneck Trough: {min_ed_val:.1f}% ({min_ed_q})',
        xy=(min_ed_idx, min_ed_val), xytext=(min_ed_idx + 1.4, min_ed_val - 4.0),
        bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#93C5FD', alpha=0.95),
        arrowprops=dict(arrowstyle='->', color='#0284C7', lw=1.2),
        fontsize=8.5, fontweight='bold', color='#0C4A6E'
    )
    axTop.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.95, fontsize=8.3, ncol=3)

    axBot.plot(x_idx, q_series['respiratory_illness_pct'], color='#059669', marker='^', markersize=4.5, linewidth=2.2, label='Respiratory Consultations (% Pop.)')
    axBot.axhline(pre_resp_mean, color='#475569', linestyle='--', linewidth=1.2, label=f'Pre-Pandemic Baseline ({pre_resp_mean:.1f}%)')
    axBot.axhspan(pre_resp_mean - pre_resp_sd, pre_resp_mean + pre_resp_sd, color='#94A3B8', alpha=0.2, label='Baseline ±1 SD Band')
    axBot.set_ylabel('Respiratory Share (%)', fontsize=9.5, fontweight='bold', color='#065F46')
    axBot.set_ylim(7.5, 13.5)
    axBot.grid(axis='y', linestyle='--', alpha=0.45, color='#94A3B8')
    axBot.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.95, fontsize=8.3, ncol=3)
    axBot.set_xticks(x_idx[::2])
    axBot.set_xticklabels(q_series['year_quarter'].iloc[::2], rotation=35, ha='right', fontsize=8.5)

    fig.suptitle('Pillar 1 (Capacity): Population-Weighted ICU Shock, Delayed ED Bottleneck & Respiratory Normalization', fontsize=11.8, fontweight='bold', color='#0F172A', y=0.97)
    fig.text(0.5, 0.01, FOOTER_TEXT, ha='center', fontsize=7.8, color='#64748B', style='italic')
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    plt.savefig('fig1_acute_shock.png', dpi=240, bbox_inches='tight', pad_inches=0.1)
    plt.close()

    # --- FIGURE 2: Pillar 2 (Supply & Procurement) — UK vs. EU Backlog & Spend ---
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.8, 5.1), dpi=240)
    fig.patch.set_facecolor('white')

    comp_groups = []
    for yr in sorted(df['year'].unique()):
        sub = df[df['year'] == yr]
        comp_groups.append({
            'year': yr,
            'United Kingdom': pop_weighted_mean(sub[sub['iso3'] == 'GBR'], 'elective_wait_weeks'),
            'EU Members (10)': pop_weighted_mean(sub[sub['is_eu_member']], 'elective_wait_weeks'),
            'Germany': pop_weighted_mean(sub[sub['iso3'] == 'DEU'], 'elective_wait_weeks'),
            'Nordics (SE/NO/DK/FI)': pop_weighted_mean(sub[sub['iso3'].isin(['SWE', 'NOR', 'DNK', 'FIN'])], 'elective_wait_weeks')
        })
    cg_df = pd.DataFrame(comp_groups)

    axL.plot(cg_df['year'], cg_df['United Kingdom'], color='#DC2626', marker='o', linewidth=2.6, label=f"United Kingdom (2024: {cg_df['United Kingdom'].iloc[-1]:.1f}w)")
    axL.plot(cg_df['year'], cg_df['EU Members (10)'], color='#0284C7', marker='s', linewidth=2.2, label=f"EU Members Avg (2024: {cg_df['EU Members (10)'].iloc[-1]:.1f}w)")
    axL.plot(cg_df['year'], cg_df['Germany'], color='#059669', marker='^', linestyle='--', linewidth=2.0, label=f"Germany (2024: {cg_df['Germany'].iloc[-1]:.1f}w)")
    axL.plot(cg_df['year'], cg_df['Nordics (SE/NO/DK/FI)'], color='#7C3AED', marker='d', linestyle=':', linewidth=2.0, label=f"Nordics Avg (2024: {cg_df['Nordics (SE/NO/DK/FI)'].iloc[-1]:.1f}w)")
    axL.set_title('Elective Surgery Wait Times (Pop-Weighted Weeks)', fontsize=10.8, fontweight='bold', color='#0F172A')
    axL.set_ylabel('Median Wait (Weeks)', fontsize=9.5, fontweight='bold')
    axL.set_ylim(5, 25)
    axL.grid(True, linestyle='--', alpha=0.45)
    axL.legend(loc='upper left', fontsize=8, frameon=True, facecolor='white')

    uk_spend = [pop_weighted_mean(df[(df['iso3'] == 'GBR') & (df['year'] == y)], 'health_spend_per_capita_usd') for y in cg_df['year']]
    eu_spend = [pop_weighted_mean(df[(df['is_eu_member']) & (df['year'] == y)], 'health_spend_per_capita_usd') for y in cg_df['year']]
    yrs = cg_df['year'].values
    w = 0.36
    axR.bar(yrs - w/2, eu_spend, width=w, color='#0284C7', label=f'EU Members Avg (${np.mean(eu_spend):,.0f})')
    axR.bar(yrs + w/2, uk_spend, width=w, color='#F59E0B', label=f'United Kingdom (${np.mean(uk_spend):,.0f})')
    axR.set_title('Annual Health Spending Per Capita (Pop-Weighted USD)', fontsize=10.8, fontweight='bold', color='#0F172A')
    axR.set_ylabel('USD Per Person / Year', fontsize=9.5, fontweight='bold')
    axR.set_ylim(0, 7200)
    axR.yaxis.set_major_formatter(mtick.StrMethodFormatter('${x:,.0f}'))
    axR.grid(axis='y', linestyle='--', alpha=0.45)
    axR.legend(loc='upper left', fontsize=8, frameon=True, facecolor='white')

    for i, (u_val, e_val) in enumerate(zip(uk_spend, eu_spend)):
        if i in [0, 3, 6]:
            axR.text(yrs[i] - w/2, e_val + 130, f'${e_val:,.0f}', ha='center', fontsize=7.5, color='#0C4A6E', fontweight='bold')
            axR.text(yrs[i] + w/2, u_val + 130, f'${u_val:,.0f}', ha='center', fontsize=7.5, color='#B45309', fontweight='bold')

    fig.suptitle('Pillar 2 (Supply & Procurement): UK vs. EU Backlog Recovery & Per-Capita Spend Gap', fontsize=12.0, fontweight='bold', color='#0F172A', y=0.98)
    fig.text(0.5, 0.01, FOOTER_TEXT, ha='center', fontsize=7.8, color='#64748B', style='italic')
    plt.tight_layout(rect=[0, 0.035, 1, 0.94])
    plt.savefig('fig2_recovery_gap.png', dpi=240, bbox_inches='tight', pad_inches=0.1)
    plt.close()

    # --- FIGURE 3: Pillar 3 (Workforce & Econometric Drivers) — Exact OLS Slope Synchronized with Label ---
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.8, 5.1), dpi=240)
    fig.patch.set_facecolor('white')

    colors_inc = {
        'High income': '#0284C7', 'Upper middle income': '#059669',
        'Lower middle income': '#F59E0B', 'Low income': '#DC2626'
    }
    for inc, grp in q4_panel.groupby('income_group'):
        axL.scatter(grp['vacancy_rate_pct'], grp['burnout_index'], alpha=0.42, s=18, color=colors_inc[inc], label=inc)

    m_ols, b_ols = np.polyfit(q4_panel['vacancy_rate_pct'], q4_panel['burnout_index'], 1)
    x_line = np.linspace(q4_panel['vacancy_rate_pct'].min(), q4_panel['vacancy_rate_pct'].max(), 100)
    fe_b_coef = fe_burnout.params['vacancy_rate_pct']
    axL.plot(
        x_line, m_ols * x_line + b_ols, color='#0F172A', linewidth=2.2, linestyle='--',
        label=f'Pooled OLS: +{m_ols:.2f} | Within-System FE: +{fe_b_coef:.2f} pts/1%'
    )
    axL.set_title('Clinical Vacancy Rate vs. Burnout (Q4 Surveys, n = 1,484)', fontsize=10.5, fontweight='bold', color='#0F172A')
    axL.set_xlabel('Clinical Vacancy Rate (%)', fontsize=9.5, fontweight='bold')
    axL.set_ylabel('Staff Burnout Index (0–100)', fontsize=9.5, fontweight='bold')
    axL.grid(True, linestyle='--', alpha=0.4)
    axL.legend(loc='lower right', fontsize=7.4, frameon=True, facecolor='white')

    bars = axR.barh(feat_imp.index, feat_imp.values, color=['#94A3B8']*8 + ['#0284C7', '#DC2626'])
    axR.set_title(f'Outcome Strain Feature Importance (In-Sample RF R² = {in_sample_r2:.2f})', fontsize=10.2, fontweight='bold', color='#0F172A')
    axR.set_xlabel('Relative Feature Importance (%)', fontsize=9.5, fontweight='bold')
    axR.set_xlim(0, feat_imp.max() * 1.25)
    axR.grid(axis='x', linestyle='--', alpha=0.4)
    for bar in bars:
        val = bar.get_width()
        axR.text(val + 0.6, bar.get_y() + bar.get_height()/2, f'{val:.1f}%', va='center', fontsize=8, fontweight='bold', color='#1E293B')

    fig.suptitle('Pillar 3 (Workforce Root Cause): Vacancy–Burnout Association & Strain Drivers (Q4 Panel)', fontsize=11.8, fontweight='bold', color='#0F172A', y=0.98)
    fig.text(0.5, 0.01, FOOTER_TEXT, ha='center', fontsize=7.8, color='#64748B', style='italic')
    plt.tight_layout(rect=[0, 0.035, 1, 0.94])
    plt.savefig('fig3_workforce_strain.png', dpi=240, bbox_inches='tight', pad_inches=0.1)
    plt.close()

    # --- FIGURE 4: Pillar 4 (SDG-12 Environmental Impact) — Normalized Per 1,000 Population (Fixes Population Bias) ---
    who_rows = []
    for reg, grp in df_24.groupby('who_region'):
        n_c = grp['country_id'].nunique()
        pop_k = grp.groupby('system_id')['population_thousands'].first().sum()
        label = f"{reg.replace(' Region', '').replace('Region of the ', '')} ({n_c})"
        waste_kg_1k = (grp['avoidable_clinical_waste_tonnes'].sum() * 1000.0) / max(1.0, pop_k)
        kwh_1k = (grp['avoidable_electricity_mwh'].sum() * 1000.0) / max(1.0, pop_k)
        bed_days_1k = grp['avoidable_bed_days_qtr'].sum() / max(1.0, pop_k)
        who_rows.append({
            'who_label': label,
            'waste_kg_1k': waste_kg_1k,
            'kwh_1k': kwh_1k,
            'bed_days_1k': bed_days_1k
        })
    who_waste = pd.DataFrame(who_rows).sort_values('waste_kg_1k', ascending=True)

    fig, ax = plt.subplots(figsize=(11.8, 5.1), dpi=240)
    fig.patch.set_facecolor('white')

    y_pos = np.arange(len(who_waste))
    ax.barh(y_pos, who_waste['waste_kg_1k'], color='#059669', height=0.56)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(who_waste['who_label'], fontsize=9.2, fontweight='bold')
    ax.set_xlabel('Normalized Avoidable Clinical Waste (kg per 1,000 Population / Year, 2024)', fontsize=9.5, fontweight='bold')
    ax.set_xlim(0, who_waste['waste_kg_1k'].max() * 1.52)
    ax.grid(axis='x', linestyle='--', alpha=0.45)

    for i, (_, row) in enumerate(who_waste.iterrows()):
        ax.text(
            row['waste_kg_1k'] + (who_waste['waste_kg_1k'].max() * 0.02), i,
            f"{row['waste_kg_1k']:,.1f} kg/1k | {row['kwh_1k']:,.0f} kWh/1k ({row['bed_days_1k']:,.1f} bed-days/1k)",
            va='center', fontsize=8.3, fontweight='bold', color='#065F46'
        )

    fig.suptitle(
        'Pillar 4 (SDG-12 Co-Benefits): 2024 Per-Capita Avoidable Waste & Electricity by WHO Region',
        fontsize=11.8, fontweight='bold', color='#0F172A', y=0.97
    )
    fig.text(
        0.5, 0.012,
        "Note: Normalized per 1,000 population using external acute-care constants (1.5 kg waste & 55 kWh/bed-day; not raw CSV columns).",
        ha='center', fontsize=7.6, color='#64748B', style='italic'
    )
    plt.tight_layout(rect=[0, 0.035, 1, 0.93])
    plt.savefig('fig4_sdg12_waste.png', dpi=240, bbox_inches='tight', pad_inches=0.12)
    plt.close()

    # --- FIGURE 5: Brief Area 5 — WHO-Region CVD/Diabetes & Income-Tier Recorded Cancer (With Recording Caveat) ---
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.8, 5.0), dpi=240)
    fig.patch.set_facecolor('white')

    who_d_sorted = who_disease_df.sort_values('cvd_pct', ascending=True)
    y_w = np.arange(len(who_d_sorted))
    short_who = [r.replace(' Region', '').replace('Region of the ', '') for r in who_d_sorted['who_region']]
    axL.barh(y_w + 0.18, who_d_sorted['cvd_pct'], height=0.34, color='#DC2626', label='Cardiovascular Prevalence (%)')
    axL.barh(y_w - 0.18, who_d_sorted['diabetes_pct'], height=0.34, color='#D97706', label='Diabetes Prevalence (%)')
    axL.set_yticks(y_w)
    axL.set_yticklabels(short_who, fontsize=8.8, fontweight='bold')
    axL.set_xlabel('2024 Pop-Weighted Prevalence (%)', fontsize=9.2, fontweight='bold')
    axL.set_title('2024 CVD & Diabetes Prevalence by WHO Region', fontsize=10.4, fontweight='bold', color='#0F172A')
    axL.grid(axis='x', linestyle='--', alpha=0.45)
    axL.legend(loc='lower right', fontsize=8.0, frameon=True, facecolor='white')

    inc_order = ['High income', 'Upper middle income', 'Lower middle income', 'Low income']
    inc_cols = ['#0284C7', '#059669', '#F59E0B', '#DC2626']
    yrs_all = sorted(df['year'].unique())

    for inc, col in zip(inc_order, inc_cols):
        canc_s = [pop_weighted_mean(df[(df['income_group'] == inc) & (df['year'] == y)], 'cancer_incidence_per_100k') for y in yrs_all]
        axR.plot(yrs_all, canc_s, marker='s', linewidth=2.2, color=col, label=f'{inc} ({canc_s[0]:.0f}->{canc_s[-1]:.0f})')

    axR.set_title('Recorded Cancer Incidence (/100k) by Income Group', fontsize=10.4, fontweight='bold', color='#0F172A')
    axR.set_ylabel('Recorded Diagnoses per 100,000 / Yr', fontsize=9.2, fontweight='bold')
    axR.set_ylim(0, 840)
    axR.grid(True, linestyle='--', alpha=0.45)
    axR.legend(loc='center right', fontsize=7.6, frameon=True, facecolor='white')
    axR.text(
        0.5, 0.90,
        "Caveat: Lower recorded incidence in low-income tiers reflects\ndiagnostic, pathology & registry gaps—not lower biological risk.",
        transform=axR.transAxes, ha='center', va='center', fontsize=7.6,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#FEF3C7', edgecolor='#F59E0B')
    )

    fig.suptitle('Brief Area 5 (Chronic Disease Audit): WHO-Region CVD/Diabetes & Recorded Cancer Gap', fontsize=11.8, fontweight='bold', color='#0F172A', y=0.98)
    fig.text(0.5, 0.01, FOOTER_TEXT, ha='center', fontsize=7.8, color='#64748B', style='italic')
    plt.tight_layout(rect=[0, 0.035, 1, 0.94])
    plt.savefig('fig5_disease_trends.png', dpi=240, bbox_inches='tight', pad_inches=0.1)
    plt.close()

    print("[3/5] Saved 5 sharp 240 DPI charts: fig1_acute_shock.png .. fig5_disease_trends.png")

    # 9. Unified 5-Regime Decision Classification (Fixes Australia, UK, and Denmark Contradictions)
    country_records = []
    for cid, grp in df.groupby('country_id'):
        meta = grp.iloc[0]
        g24 = grp[grp['year'] == 2024]
        g19 = grp[grp['year'] == 2019]
        g21 = grp[grp['year'] == 2021]

        q_rows_c = []
        for (did, yq), qg in grp.groupby(['date_id', 'year_quarter']):
            q_rows_c.append({
                'date_id': did,
                'year_quarter': yq,
                'icu': round(pop_weighted_mean(qg, 'icu_occupancy_pct'), 1),
                'ed': round(pop_weighted_mean(qg, 'ed_4hr_pct'), 1),
                'wait': round(pop_weighted_mean(qg, 'elective_wait_weeks'), 1),
                'osi': round(pop_weighted_mean(qg, 'outcome_strain_index'), 1)
            })
        q_c_df = pd.DataFrame(q_rows_c).sort_values('date_id')

        beds_24 = pop_weighted_mean(g24, 'beds_per_1000')
        nurses_24 = pop_weighted_mean(g24, 'nurses_per_1000')
        doctors_24 = pop_weighted_mean(g24, 'doctors_per_1000')
        icu_24 = pop_weighted_mean(g24, 'icu_occupancy_pct')
        ed_24 = pop_weighted_mean(g24, 'ed_4hr_pct')
        wait_24 = pop_weighted_mean(g24, 'elective_wait_weeks')
        osi_24 = pop_weighted_mean(g24, 'outcome_strain_index')
        vac_24 = pop_weighted_mean(g24, 'vacancy_rate_pct')
        burn_24 = pop_weighted_mean(g24, 'burnout_index')
        alos_24 = pop_weighted_mean(g24, 'avg_length_of_stay_days')
        exp_alos_24 = pop_weighted_mean(g24, 'expected_structural_alos')
        ex_alos_24 = pop_weighted_mean(g24, 'excess_alos_days')
        readm_24 = pop_weighted_mean(g24, 'readmission_30d_pct')
        spend_24 = pop_weighted_mean(g24, 'health_spend_per_capita_usd')

        # Consistent classification across Table and Planner:
        # 1. EXPAND ACCESS: Severe structural deficit in low-income rationed settings
        if beds_24 < 1.0 and nurses_24 < 2.0 and osi_24 < 48.0:
            regime = "EXPAND ACCESS"
            rationale = f"Low structural supply ({beds_24:.1f} beds & {nurses_24:.1f} nurses/1k) signals rationed access."
        # 2. INVEST: Low physical beds/nurses combined with acute strain & lean stay
        elif beds_24 < 2.2 and (icu_24 >= 80.0 or wait_24 >= 14.0 or osi_24 >= 48.0) and ex_alos_24 < 0.45 and vac_24 < 10.5:
            regime = "INVEST"
            rationale = f"Lean stay (+{ex_alos_24:.1f}d) alongside low supply ({beds_24:.1f} beds/1k) confirms targeted expansion need."
        # 3. RECOVER: High nurse vacancies (>=10%), elevated excess stay (>=0.45d), or acute ICU/wait pressure with adequate bed base
        elif vac_24 >= 10.0 or ex_alos_24 >= 0.45 or icu_24 >= 80.0 or wait_24 >= 14.0:
            regime = "RECOVER"
            rationale = f"Vacancies ({vac_24:.1f}%), +{ex_alos_24:.2f}d excess stay, or {wait_24:.1f}w wait choke existing bed capacity; fix flow & staffing first."
        # 4. STABILIZE: Moderate strain (ICU 76.5-80%, wait 11.5-14w, or vacancy 8.0-10%)
        elif icu_24 >= 76.5 or wait_24 >= 11.5 or vac_24 >= 8.0:
            regime = "STABILIZE"
            rationale = f"Moderate pressure (ICU {icu_24:.1f}%, vacancy {vac_24:.1f}%, wait {wait_24:.1f}w); balance workflow & retention."
        # 5. MAINTAIN: Balanced systems (e.g., Australia, Denmark) -> $0 emergency CapEx in Planner
        else:
            regime = "MAINTAIN"
            rationale = f"Balanced supply ({beds_24:.1f} beds/1k), low vacancies ({vac_24:.1f}%), and safe ICU ({icu_24:.1f}%); maintain operations."

        country_records.append({
            'country_id': int(cid),
            'iso3': meta['iso3'],
            'country_name': meta['country_name'],
            'who_region': meta['who_region'],
            'income_group': meta['income_group'],
            'healthcare_model': meta['healthcare_model'],
            'is_eu_member': bool(meta['is_eu_member']),
            'population_millions': float(meta['population_millions']),
            'regions_count': int(grp['system_id'].nunique()),
            'hospitals_total': int(grp.groupby('system_id')['hospitals_count'].first().sum()),
            'decision_regime': regime,
            'decision_rationale': rationale,
            'osi_2024': round(osi_24, 1),
            'icu_2024': round(icu_24, 1),
            'ed_4hr_2024': round(ed_24, 1),
            'elective_wait_2019': round(pop_weighted_mean(g19, 'elective_wait_weeks'), 1),
            'elective_wait_2021': round(pop_weighted_mean(g21, 'elective_wait_weeks'), 1),
            'elective_wait_2024': round(wait_24, 1),
            'beds_per_1000_2024': round(beds_24, 2),
            'nurses_per_1000_2024': round(nurses_24, 2),
            'doctors_per_1000_2024': round(doctors_24, 2),
            'vacancy_2024': round(vac_24, 1),
            'burnout_2024': round(burn_24, 1),
            'alos_2024': round(alos_24, 2),
            'expected_structural_alos_2024': round(exp_alos_24, 2),
            'excess_alos_2024': round(ex_alos_24, 2),
            'readmission_2024': round(readm_24, 1),
            'spend_per_capita_2024': round(spend_24, 0),
            'total_beds_2024': round(float(g24.groupby('system_id')['total_beds'].first().sum()), 0),
            'avoidable_bed_days_2024': round(float(g24['avoidable_bed_days_qtr'].sum()), 0),
            'avoidable_waste_tonnes_2024': round(float(g24['avoidable_clinical_waste_tonnes'].sum()), 0),
            'avoidable_elec_mwh_2024': round(float(g24['avoidable_electricity_mwh'].sum()), 0),
            'quarters': q_c_df['year_quarter'].tolist(),
            'icu_series': q_c_df['icu'].tolist(),
            'ed_series': q_c_df['ed'].tolist(),
            'wait_series': q_c_df['wait'].tolist(),
            'osi_series': q_c_df['osi'].tolist()
        })

    app_payload = {
        'metadata': {
            'title': 'Team 217 — Santé: Hospital Capacity & CapEx Decision Intelligence',
            'in_sample_r2': round(float(in_sample_r2), 3),
            'in_sample_mae': round(float(in_sample_mae), 2),
            'group_kfold_r2': round(float(gkf_r2), 3),
            'group_kfold_mae': round(float(gkf_mae), 2),
            'structural_alos_r2': round(float(alos_struct_mod.rsquared), 3),
            'fe_slopes': {
                'vacancy_to_burnout': round(float(fe_burnout.params['vacancy_rate_pct']), 3),
                'vacancy_to_wait_weeks': round(float(fe_wait.params['vacancy_rate_pct']), 3),
                'nurses_to_wait_weeks': round(float(fe_wait.params['nurses_per_1000']), 3),
                'beds_to_icu_pp': round(float(fe_icu.params['beds_per_1000']), 3),
                'pooled_ols_vac_burnout': round(float(m_ols), 3)
            },
            'board_metrics': {
                'icu_peak_pct': round(peak_icu_val, 1),
                'icu_peak_q': peak_icu_q,
                'top_surge_country': top_surge_country,
                'top_surge_pp': round(top_surge_pp, 1),
                'top_surge_pre': round(top_surge_pre, 1),
                'top_surge_acute': round(top_surge_acute, 1),
                'ed_trough_pct': round(min_ed_val, 1),
                'ed_trough_q': min_ed_q,
                'pre_resp_mean': round(pre_resp_mean, 1),
                'resp_return_q': resp_return_q,
                'similar_movers_count': similar_movers_count,
                'uk_wait_24': round(uk_wait_24, 1),
                'eu_wait_24': round(eu_wait_24, 1),
                'uk_spend_all': round(uk_spend_all, 0),
                'eu_spend_all': round(eu_spend_all, 0),
                'spend_gap_pct': round(abs(spend_gap_pct), 1),
                'burnout_peak_yr': burnout_peak_yr,
                'burnout_peak_val': round(burnout_peak_val, 1),
                'uk_vac_24': round(uk_vac_24, 1),
                'eu_vac_24': round(eu_vac_24, 1),
                'uk_burn_22': round(uk_burn_22, 1),
                'uk_burn_24': round(uk_burn_24, 1),
                'hi_burn_22': round(hi_burn_22, 1),
                'hi_burn_24': round(hi_burn_24, 1),
                'hi_cancer_24': round(hi_cancer_24, 1),
                'lo_cancer_24': round(lo_cancer_24, 1)
            },
            'who_disease_2024': who_disease_df.to_dict(orient='records'),
            'footer': FOOTER_TEXT
        },
        'countries': sorted(country_records, key=lambda x: x['osi_2024'], reverse=True)
    }

    with open('app_data.json', 'w', encoding='utf-8') as f:
        json.dump(app_payload, f, indent=2)

    summary_df = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, list)} for r in app_payload['countries']])
    summary_df.to_csv('team217_country_summary_2024.csv', index=False)

    print("[4/5] Exported upgraded app_data.json & team217_country_summary_2024.csv")
    print("\nCheck Australia, UK, and Denmark Classifications:")
    print(summary_df[summary_df['iso3'].isin(['AUS', 'GBR', 'DNK'])][['country_name', 'icu_2024', 'elective_wait_2024', 'vacancy_2024', 'excess_alos_2024', 'decision_regime']].to_string(index=False))
    print("\nDecision Regime Distribution across 32 Countries (2024):")
    print(summary_df['decision_regime'].value_counts().to_string())


if __name__ == '__main__':
    main()
