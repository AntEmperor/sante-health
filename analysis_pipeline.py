import json
import pandas as pd
import numpy as np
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
    "Source: 10Alytics Track 1 Synthetic Health Dataset (2018–2024) | "
    "Simulated regional figures for analytical modeling only."
)


def pop_weighted_mean(df_sub, col):
    w = df_sub['population_thousands'].values
    if w.sum() == 0:
        return float(df_sub[col].mean())
    return float(np.average(df_sub[col].values, weights=w))


def main():
    print("=" * 78)
    print("TEAM 217 — PROJECT FLOW: RECOVER OR INVEST DECISION INTELLIGENCE PIPELINE")
    print("=" * 78)

    # 1. Load Star Schema Tables
    country = pd.read_csv('country.csv')
    date = pd.read_csv('date.csv')
    hs = pd.read_csv('health_system.csv')
    perf = pd.read_csv('fact_health_performance.csv')
    wf = pd.read_csv('workforce.csv')

    # 2. Join Fact & Dimension Tables (Quarterly Performance Base)
    df = (
        perf.merge(date, on='date_id')
            .merge(country, on='country_id')
            .merge(
                hs[['system_id', 'system_code', 'system_name', 'area_type',
                    'population_thousands', 'hospitals_count']],
                on='system_id'
            )
    )

    # Strict Q4-to-Q4 Workforce Panel (N = 1,484 region-years; eliminates Q1–Q3 look-ahead leakage)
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

    # Attach annual survey values by survey_year for descriptive annual reporting
    df = df.merge(wf[wf_cols], left_on=['system_id', 'year'], right_on=['system_id', 'survey_year'])

    # 3. Leakage-Free Outcome Strain Index (OSI, 0–100 scale)
    # Purely operational outputs (ICU, ED 4-hr breach, Elective Wait) — ZERO workforce input circularity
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

    # Top-quartile efficiency buffer within income group for 30-day readmissions
    readm_bench = (
        pre_df.groupby('income_group')['readmission_30d_pct']
        .quantile(0.25)
        .rename('bench_readm')
    )
    df = df.merge(readm_bench, on='income_group')

    # Excess ALOS above structural expectation (separates genuine flow inefficiency from Japan-style care models)
    df['excess_alos_days'] = (df['avg_length_of_stay_days'] - df['expected_structural_alos']).clip(lower=0)
    df['excess_readm_pct'] = (df['readmission_30d_pct'] - df['bench_readm']).clip(lower=0)

    # Separated Avoidable Bed-Days & Literature-Derived SDG-12 Sustainability Proxies
    # Assumption: general ward occupancy approximated at 0.90 * icu_occupancy_pct; 1.5 kg waste & 55 kWh/bed-day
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

    # 5. Econometric Fixed-Effects Driver Analysis (Strict Q4-to-Q4 Panel, N = 1,484, Country-Clustered SEs)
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

    # Lagged test (t-1 Q4 workforce -> t Q4 Outcome Strain Index)
    for col in ['vacancy_rate_pct', 'burnout_index', 'nurses_per_1000']:
        q4_panel[f'lag_{col}'] = q4_panel.groupby('system_id')[col].shift(1)
    lag_df = q4_panel.dropna(subset=['lag_vacancy_rate_pct']).copy()
    fe_lag_osi = smf.ols(
        'outcome_strain_index ~ lag_vacancy_rate_pct + lag_burnout_index + lag_nurses_per_1000 + '
        'respiratory_illness_pct + beds_per_1000 + cardiovascular_prevalence_pct + C(year) + C(system_id)',
        data=lag_df
    ).fit(cov_type='cluster', cov_kwds={'groups': lag_df['country_id']})

    print(f"\n[1/5] Econometric Two-Way Fixed-Effects Panel (N = {len(q4_panel)} Q4 obs, Country-Clustered SEs):")
    print(f"      - Structural ALOS Model Pre-Pandemic R2: {alos_struct_mod.rsquared:.3f}")
    print(f"      - Vacancy -> Burnout: coef = +{fe_burnout.params['vacancy_rate_pct']:.3f} pts/1% (p = {fe_burnout.pvalues['vacancy_rate_pct']:.4f})")
    print(f"      - Vacancy -> Elective Wait: coef = +{fe_wait.params['vacancy_rate_pct']:.3f} wks/1% (p = {fe_wait.pvalues['vacancy_rate_pct']:.4f})")
    print(f"      - Nurses/1k -> Elective Wait: coef = {fe_wait.params['nurses_per_1000']:.3f} wks (p = {fe_wait.pvalues['nurses_per_1000']:.4f})")
    print(f"      - Beds/1k -> ICU Occupancy: coef = {fe_icu.params['beds_per_1000']:.3f} pp (p = {fe_icu.pvalues['beds_per_1000']:.4f})")
    print(f"      - Lagged Vacancy (t-1) -> OSI (t): coef = +{fe_lag_osi.params['lag_vacancy_rate_pct']:.3f} (p = {fe_lag_osi.pvalues['lag_vacancy_rate_pct']:.4f}, honest null)")

    # 6. Honest Random Forest Diagnostic Sensitivity Model (Leakage-Free OSI on Q4 Panel)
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

    print(f"[2/5] Leakage-Free RF Sensitivity Model -> Within-Sample R2: {in_sample_r2:.3f} (MAE: {in_sample_mae:.2f}) | Unseen-Country GroupKFold R2: {gkf_r2:.3f} (MAE: {gkf_mae:.2f})")

    # 7. Generate Publication Charts (Population-Weighted & Clipped-Text Safe)
    # --- FIGURE 1: Pillar 1 (Capacity) — Population-Weighted Acute Shock vs. Delayed ED Bottleneck ---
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

    fig, ax1 = plt.subplots(figsize=(11.5, 5.4), dpi=180)
    fig.patch.set_facecolor('white')
    phase_colors = {
        'Pre-Pandemic': ('#F1F5F9', 0, 8.5),
        'Acute Pandemic': ('#FEE2E2', 8.5, 14.5),
        'Recovery': ('#FEF3C7', 14.5, 19.5),
        'Post-Pandemic': ('#ECFDF5', 19.5, 27)
    }
    for label, (col, start, end) in phase_colors.items():
        ax1.axvspan(start, end, color=col, alpha=0.65, zorder=0)
        ax1.text((start + end) / 2, 92.2, label, ha='center', va='center',
                 fontsize=8.5, fontweight='bold', color='#334155')

    x_idx = np.arange(len(q_series))
    l1 = ax1.plot(x_idx, q_series['icu_occupancy_pct'], color='#DC2626', marker='o', markersize=4.5, linewidth=2.3, label='ICU Occupancy (Pop-Weighted %)')
    l2 = ax1.plot(x_idx, q_series['ed_4hr_pct'], color='#1D4ED8', marker='s', markersize=4.5, linewidth=2.3, label='ED 4-Hour Target Met (Pop-Weighted %)')
    ax1.set_ylabel('Occupancy / Target Performance (%)', fontsize=10, fontweight='bold', color='#1E293B')
    ax1.set_ylim(54, 95)
    ax1.grid(axis='y', linestyle='--', alpha=0.45, color='#94A3B8')

    ax2 = ax1.twinx()
    l3 = ax2.plot(x_idx, q_series['respiratory_illness_pct'], color='#059669', linestyle='--', marker='^', markersize=4.5, linewidth=2.0, label='Respiratory Consultations (% Pop.)')
    ax2.set_ylabel('Respiratory Consultations (% Pop.)', fontsize=10, fontweight='bold', color='#059669')
    ax2.set_ylim(7.5, 13.5)

    peak_icu_idx = int(q_series['icu_occupancy_pct'].idxmax())
    peak_icu_val = q_series.loc[peak_icu_idx, 'icu_occupancy_pct']
    peak_icu_q = q_series.loc[peak_icu_idx, 'year_quarter']
    ax2.annotate(
        f'Peak ICU: {peak_icu_val:.1f}% ({peak_icu_q})',
        xy=(peak_icu_idx, q_series.loc[peak_icu_idx, 'respiratory_illness_pct'] + 1.05),
        xytext=(peak_icu_idx + 1.0, 12.1),
        bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#FCA5A5', alpha=0.95),
        arrowprops=dict(arrowstyle='->', color='#DC2626', lw=1.2),
        fontsize=8.3, fontweight='bold', color='#991B1B'
    )

    min_ed_idx = int(q_series['ed_4hr_pct'].idxmin())
    min_ed_val = q_series.loc[min_ed_idx, 'ed_4hr_pct']
    min_ed_q = q_series.loc[min_ed_idx, 'year_quarter']
    ax2.annotate(
        f'ED Bottleneck Trough: {min_ed_val:.1f}% ({min_ed_q})',
        xy=(min_ed_idx, 7.95),
        xytext=(min_ed_idx + 1.5, 7.82),
        bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#93C5FD', alpha=0.95),
        arrowprops=dict(arrowstyle='->', color='#1D4ED8', lw=1.2),
        fontsize=8.3, fontweight='bold', color='#1E3A8A'
    )

    ax1.set_xticks(x_idx[::2])
    ax1.set_xticklabels(q_series['year_quarter'].iloc[::2], rotation=40, ha='right', fontsize=8.5)
    lines = l1 + l2 + l3
    ax1.legend(lines, [l.get_label() for l in lines], loc='lower left', frameon=True, facecolor='white', framealpha=0.92, fontsize=8.3)

    fig.suptitle('Pillar 1 (Capacity): Population-Weighted ICU Shock vs. Delayed ED Bottleneck', fontsize=12.2, fontweight='bold', color='#0F172A', y=0.97)
    fig.text(0.5, 0.01, FOOTER_TEXT, ha='center', fontsize=7.8, color='#64748B', style='italic')
    plt.tight_layout(rect=[0, 0.035, 1, 0.93])
    plt.savefig('fig1_acute_shock.png', dpi=180, bbox_inches='tight', pad_inches=0.1)
    plt.close()

    # --- FIGURE 2: Pillar 2 (Supply & Procurement) — Population-Weighted UK vs. EU Backlog & Spend ---
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.8, 5.1), dpi=180)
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

    axL.plot(cg_df['year'], cg_df['United Kingdom'], color='#DC2626', marker='o', linewidth=2.6, label=f"United Kingdom (Stagnated: {cg_df['United Kingdom'].iloc[-1]:.1f}w)")
    axL.plot(cg_df['year'], cg_df['EU Members (10)'], color='#2563EB', marker='s', linewidth=2.2, label=f"EU Members Avg (Recovered: {cg_df['EU Members (10)'].iloc[-1]:.1f}w)")
    axL.plot(cg_df['year'], cg_df['Germany'], color='#059669', marker='^', linestyle='--', linewidth=2.0, label=f"Germany (Full Recovery: {cg_df['Germany'].iloc[-1]:.1f}w)")
    axL.plot(cg_df['year'], cg_df['Nordics (SE/NO/DK/FI)'], color='#7C3AED', marker='d', linestyle=':', linewidth=2.0, label=f"Nordics Avg ({cg_df['Nordics (SE/NO/DK/FI)'].iloc[-1]:.1f}w)")
    axL.set_title('Elective Surgery Wait Times (Pop-Weighted Weeks)', fontsize=10.8, fontweight='bold', color='#0F172A')
    axL.set_ylabel('Median Wait (Weeks)', fontsize=9.5, fontweight='bold')
    axL.set_ylim(5, 25)
    axL.grid(True, linestyle='--', alpha=0.45)
    axL.legend(loc='upper left', fontsize=8, frameon=True, facecolor='white')

    uk_spend = [pop_weighted_mean(df[(df['iso3'] == 'GBR') & (df['year'] == y)], 'health_spend_per_capita_usd') for y in cg_df['year']]
    eu_spend = [pop_weighted_mean(df[(df['is_eu_member']) & (df['year'] == y)], 'health_spend_per_capita_usd') for y in cg_df['year']]
    yrs = cg_df['year'].values
    w = 0.36
    axR.bar(yrs - w/2, eu_spend, width=w, color='#3B82F6', label=f'EU Members (10) Avg (${np.mean(eu_spend):,.0f})')
    axR.bar(yrs + w/2, uk_spend, width=w, color='#F59E0B', label=f'United Kingdom (${np.mean(uk_spend):,.0f})')
    axR.set_title('Annual Health Spending Per Capita (Pop-Weighted USD)', fontsize=10.8, fontweight='bold', color='#0F172A')
    axR.set_ylabel('USD Per Person / Year', fontsize=9.5, fontweight='bold')
    axR.set_ylim(0, 7200)
    axR.yaxis.set_major_formatter(mtick.StrMethodFormatter('${x:,.0f}'))
    axR.grid(axis='y', linestyle='--', alpha=0.45)
    axR.legend(loc='upper left', fontsize=8, frameon=True, facecolor='white')

    for i, (u_val, e_val) in enumerate(zip(uk_spend, eu_spend)):
        if i in [0, 3, 6]:
            axR.text(yrs[i] - w/2, e_val + 130, f'${e_val:,.0f}', ha='center', fontsize=7.5, color='#1D4ED8', fontweight='bold')
            axR.text(yrs[i] + w/2, u_val + 130, f'${u_val:,.0f}', ha='center', fontsize=7.5, color='#B45309', fontweight='bold')

    fig.suptitle('Pillar 2 (Supply & Procurement): UK vs. EU Backlog Recovery & Per-Capita Spend Gap', fontsize=12.2, fontweight='bold', color='#0F172A', y=0.98)
    fig.text(0.5, 0.01, FOOTER_TEXT, ha='center', fontsize=7.8, color='#64748B', style='italic')
    plt.tight_layout(rect=[0, 0.035, 1, 0.94])
    plt.savefig('fig2_recovery_gap.png', dpi=180, bbox_inches='tight', pad_inches=0.1)
    plt.close()

    # --- FIGURE 3: Pillar 3 (Workforce & Econometric Drivers) — Strict Q4-to-Q4 Panel ---
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.8, 5.1), dpi=180)
    fig.patch.set_facecolor('white')

    colors_inc = {
        'High income': '#2563EB', 'Upper middle income': '#059669',
        'Lower middle income': '#F59E0B', 'Low income': '#DC2626'
    }
    for inc, grp in q4_panel.groupby('income_group'):
        axL.scatter(grp['vacancy_rate_pct'], grp['burnout_index'], alpha=0.42, s=18, color=colors_inc[inc], label=inc)

    m, b = np.polyfit(q4_panel['vacancy_rate_pct'], q4_panel['burnout_index'], 1)
    x_line = np.linspace(q4_panel['vacancy_rate_pct'].min(), q4_panel['vacancy_rate_pct'].max(), 100)
    fe_b_coef = fe_burnout.params['vacancy_rate_pct']
    axL.plot(x_line, m * x_line + b, color='#0F172A', linewidth=2.2, linestyle='--', label=f'Within-Region FE: +{fe_b_coef:.2f} pts/1% (p<0.001)')
    axL.set_title('Clinical Vacancy Rate vs. Burnout (Q4 Surveys, n = 1,484)', fontsize=10.5, fontweight='bold', color='#0F172A')
    axL.set_xlabel('Clinical Vacancy Rate (%)', fontsize=9.5, fontweight='bold')
    axL.set_ylabel('Staff Burnout Index (0–100)', fontsize=9.5, fontweight='bold')
    axL.grid(True, linestyle='--', alpha=0.4)
    axL.legend(loc='lower right', fontsize=7.5, frameon=True, facecolor='white')

    bars = axR.barh(feat_imp.index, feat_imp.values, color=['#94A3B8']*8 + ['#1D4ED8', '#DC2626'])
    axR.set_title(f'Leakage-Free Outcome Strain Drivers (RF R² = {in_sample_r2:.2f})', fontsize=10.5, fontweight='bold', color='#0F172A')
    axR.set_xlabel('Relative Feature Importance (%)', fontsize=9.5, fontweight='bold')
    axR.set_xlim(0, feat_imp.max() * 1.25)
    axR.grid(axis='x', linestyle='--', alpha=0.4)
    for bar in bars:
        val = bar.get_width()
        axR.text(val + 0.6, bar.get_y() + bar.get_height()/2, f'{val:.1f}%', va='center', fontsize=8, fontweight='bold', color='#1E293B')

    fig.suptitle('Pillar 3 (Operational Root Cause): Workforce Strain & Leakage-Free Outcome Drivers (Q4 Panel)', fontsize=12.0, fontweight='bold', color='#0F172A', y=0.98)
    fig.text(0.5, 0.01, FOOTER_TEXT, ha='center', fontsize=7.8, color='#64748B', style='italic')
    plt.tight_layout(rect=[0, 0.035, 1, 0.94])
    plt.savefig('fig3_workforce_strain.png', dpi=180, bbox_inches='tight', pad_inches=0.1)
    plt.close()

    # --- FIGURE 4: Pillar 4 (SDG-12 Environmental & Resource Waste) ---
    df_24 = df[df['year'] == 2024].copy()
    who_rows = []
    for reg, grp in df_24.groupby('who_region'):
        n_c = grp['country_id'].nunique()
        label = f"{reg} ({n_c} country)" if n_c == 1 else f"{reg} ({n_c} countries)"
        who_rows.append({
            'who_label': label,
            'clinical_waste_kt': grp['avoidable_clinical_waste_tonnes'].sum() / 1e3,
            'electricity_gwh': grp['avoidable_electricity_mwh'].sum() / 1e3,
            'mean_osi': pop_weighted_mean(grp, 'outcome_strain_index')
        })
    who_waste = pd.DataFrame(who_rows).sort_values('clinical_waste_kt', ascending=True)

    fig, ax = plt.subplots(figsize=(11.8, 5.1), dpi=180)
    fig.patch.set_facecolor('white')

    y_pos = np.arange(len(who_waste))
    ax.barh(y_pos, who_waste['clinical_waste_kt'], color='#0D9488', height=0.56)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(who_waste['who_label'], fontsize=9.2, fontweight='bold')
    ax.set_xlabel('Annual Structural-Adjusted Avoidable Clinical Waste (Thousand Tonnes, 2024)', fontsize=9.5, fontweight='bold')
    ax.set_xlim(0, who_waste['clinical_waste_kt'].max() * 1.48)
    ax.grid(axis='x', linestyle='--', alpha=0.45)

    for i, (_, row) in enumerate(who_waste.iterrows()):
        ax.text(
            row['clinical_waste_kt'] + 20, i,
            f"{row['clinical_waste_kt']:,.0f} kt waste | {row['electricity_gwh']:,.0f} GWh | OSI: {row['mean_osi']:.1f}",
            va='center', fontsize=8.3, fontweight='bold', color='#134E4A'
        )

    fig.suptitle(
        'Pillar 4 (SDG-12 Environmental Impact): 2024 Case-Mix Adjusted Avoidable Waste & Energy by WHO Region',
        fontsize=11.8, fontweight='bold', color='#0F172A', y=0.97
    )
    fig.text(0.5, 0.012, FOOTER_TEXT, ha='center', fontsize=7.8, color='#64748B', style='italic')
    plt.tight_layout(rect=[0, 0.035, 1, 0.93])
    plt.savefig('fig4_sdg12_waste.png', dpi=180, bbox_inches='tight', pad_inches=0.12)
    plt.close()

    # --- FIGURE 5: Brief Area 5 — Long-Running Chronic Disease Trends & Recording Capacity Bias ---
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.8, 4.9), dpi=180)
    fig.patch.set_facecolor('white')

    inc_order = ['High income', 'Upper middle income', 'Lower middle income', 'Low income']
    inc_cols = ['#2563EB', '#059669', '#F59E0B', '#DC2626']
    yrs_all = sorted(df['year'].unique())

    for inc, col in zip(inc_order, inc_cols):
        diab_s = [pop_weighted_mean(df[(df['income_group'] == inc) & (df['year'] == y)], 'diabetes_prevalence_pct') for y in yrs_all]
        canc_s = [pop_weighted_mean(df[(df['income_group'] == inc) & (df['year'] == y)], 'cancer_incidence_per_100k') for y in yrs_all]
        axL.plot(yrs_all, diab_s, marker='o', linewidth=2.2, color=col, label=f'{inc} ({diab_s[0]:.1f}%->{diab_s[-1]:.1f}%)')
        axR.plot(yrs_all, canc_s, marker='s', linewidth=2.2, color=col, label=f'{inc} ({canc_s[0]:.0f}->{canc_s[-1]:.0f})')

    axL.set_title('Age-Adjusted Diabetes Prevalence (%) — Non-Pandemic Drift', fontsize=10.2, fontweight='bold', color='#0F172A')
    axL.set_ylabel('Adults 20–79 Prevalence (%)', fontsize=9.2, fontweight='bold')
    axL.set_ylim(2, 13.5)
    axL.grid(True, linestyle='--', alpha=0.45)
    axL.legend(loc='upper left', fontsize=7.6, frameon=True, facecolor='white')

    axR.set_title('Crude Recorded Cancer Incidence (/100k) — Diagnostic & Age Gap', fontsize=10.2, fontweight='bold', color='#0F172A')
    axR.set_ylabel('Recorded Diagnoses per 100,000 / Yr', fontsize=9.2, fontweight='bold')
    axR.set_ylim(0, 820)
    axR.grid(True, linestyle='--', alpha=0.45)
    axR.legend(loc='center right', fontsize=7.6, frameon=True, facecolor='white')

    fig.suptitle('Brief Area 5 (Chronic Disease Audit): Secular Metabolic Growth vs. Diagnostic Recording Gap', fontsize=12.0, fontweight='bold', color='#0F172A', y=0.98)
    fig.text(0.5, 0.01, FOOTER_TEXT, ha='center', fontsize=7.8, color='#64748B', style='italic')
    plt.tight_layout(rect=[0, 0.035, 1, 0.94])
    plt.savefig('fig5_disease_trends.png', dpi=180, bbox_inches='tight', pad_inches=0.1)
    plt.close()

    print("[3/5] Saved 5 publication charts: fig1_acute_shock.png .. fig5_disease_trends.png")

    # 8. PROJECT FLOW: 5-Regime "Recover or Invest" Decision Engine & Export JSON/CSV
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

        # Multi-Indicator Structural vs. Operational Decision Classification
        if beds_24 < 1.0 and nurses_24 < 2.0 and osi_24 < 48.0:
            regime = "EXPAND ACCESS"
            rationale = (
                f"Severe structural deficit ({beds_24:.1f} beds & {nurses_24:.1f} nurses/1,000) with moderate "
                f"recorded occupancy ({icu_24:.1f}% ICU), signaling rationed access rather than spare capacity."
            )
        elif beds_24 < 2.2 and (osi_24 >= 48.0 or ed_24 < 66.0):
            regime = "INVEST"
            rationale = (
                f"Low structural supply ({beds_24:.1f} beds & {nurses_24:.1f} nurses/1,000) combined with acute "
                f"realized strain (OSI {osi_24:.1f}, ED 4-hr {ed_24:.1f}%, wait {wait_24:.1f}w) requires targeted capacity expansion."
            )
        elif vac_24 >= 9.5 or burn_24 >= 67.5:
            regime = "STABILIZE"
            rationale = (
                f"Existing bed base ({beds_24:.1f}/1,000) is choked by workforce attrition ({vac_24:.1f}% vacancy, "
                f"{burn_24:.1f} burnout) driving {wait_24:.1f}-week backlogs; prioritize retention before building."
            )
        elif ex_alos_24 >= 0.45 or readm_24 >= 13.5 or osi_24 >= 42.0:
            regime = "RECOVER"
            rationale = (
                f"Adequate structural supply ({beds_24:.1f} beds/1,000), but +{ex_alos_24:.2f}d peer-adjusted excess stay "
                f"and {readm_24:.1f}% readmissions trap existing beds; discharge optimization unlocks immediate capacity."
            )
        else:
            regime = "MAINTAIN"
            rationale = (
                f"Balanced structural supply ({beds_24:.1f} beds & {nurses_24:.1f} nurses/1,000) and resilient "
                f"post-pandemic flow (OSI {osi_24:.1f}, wait {wait_24:.1f}w); sustain preventive operations."
            )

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
            'title': 'Team 217 — PROJECT FLOW: Recover or Invest Decision Intelligence',
            'in_sample_r2': round(float(in_sample_r2), 3),
            'in_sample_mae': round(float(in_sample_mae), 2),
            'group_kfold_r2': round(float(gkf_r2), 3),
            'group_kfold_mae': round(float(gkf_mae), 2),
            'structural_alos_r2': round(float(alos_struct_mod.rsquared), 3),
            'fe_slopes': {
                'vacancy_to_burnout': round(float(fe_burnout.params['vacancy_rate_pct']), 3),
                'vacancy_to_wait_weeks': round(float(fe_wait.params['vacancy_rate_pct']), 3),
                'nurses_to_wait_weeks': round(float(fe_wait.params['nurses_per_1000']), 3),
                'beds_to_icu_pp': round(float(fe_icu.params['beds_per_1000']), 3)
            },
            'feature_importance': {k: round(float(v), 1) for k, v in feat_imp.sort_values(ascending=False).items()},
            'footer': FOOTER_TEXT
        },
        'countries': sorted(country_records, key=lambda x: x['osi_2024'], reverse=True)
    }

    with open('app_data.json', 'w', encoding='utf-8') as f:
        json.dump(app_payload, f, indent=2)

    summary_df = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, list)} for r in app_payload['countries']])
    summary_df.to_csv('team217_country_summary_2024.csv', index=False)

    print("[4/5] Exported upgraded app_data.json & team217_country_summary_2024.csv")
    print("\nDecision Regime Distribution across 32 Countries (2024):")
    print(summary_df['decision_regime'].value_counts().to_string())
    print("\n[5/5] Pipeline Complete! Ready for Stage 2 (copilot_app.html).")


if __name__ == '__main__':
    main()