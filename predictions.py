import pandas as pd
import numpy as np
import pickle


print("\n" + "="*80)
print("RISK PREDICTIONS & MEASURES ")
print("="*80)

BASE = '/home/BUN/Desktop/deb/'

model_rf = pickle.load(open(BASE + 'model_random_forest.pkl', 'rb'))
model_gb = pickle.load(open(BASE + 'model_gradient_boosting.pkl', 'rb'))
scaler = pickle.load(open(BASE + 'scaler.pkl', 'rb'))

daily_aqi = pd.read_csv(BASE + '01_daily_aqi.csv')
daily_aqi['Date'] = pd.to_datetime(daily_aqi['Date'])
daily_aqi['Year'] = daily_aqi['Date'].dt.year
daily_aqi['Month'] = daily_aqi['Date'].dt.month

expected_cols = list(scaler.feature_names_in_)
print(f"\nModel expects features: {expected_cols}")

daily_aqi = daily_aqi.sort_values(['State', 'Date'])

for col in ['PM2_5', 'PM10', 'NO2']:
    daily_aqi[f'{col}_7d'] = (
        daily_aqi.groupby('State')[col]
        .transform(lambda s: s.rolling(7, min_periods=1).mean())
    )

daily_aqi['PM_ratio'] = daily_aqi['PM2_5'] / daily_aqi['PM10'].replace(0, np.nan)
daily_aqi['Temp_Humidity'] = daily_aqi['Temp'] * daily_aqi['Humidity'] / 100

daily_aqi = daily_aqi.dropna(subset=[c for c in expected_cols if c in daily_aqi.columns])

missing = [c for c in expected_cols if c not in daily_aqi.columns]
if missing:
    raise ValueError(f"daily_aqi is missing columns the scaler expects: {missing}. "
                      f"Check that risk_improved.py's feature_cols matches this script.")

X_all = daily_aqi[expected_cols].copy()
X_all_scaled = scaler.transform(X_all.values)

daily_aqi['Predicted_Health_Burden_RF'] = model_rf.predict(X_all_scaled)
daily_aqi['Predicted_Health_Burden_GB'] = model_gb.predict(X_all_scaled)
daily_aqi['Predicted_Health_Burden_Ensemble'] = (
    daily_aqi['Predicted_Health_Burden_RF'] + daily_aqi['Predicted_Health_Burden_GB']
) / 2


def get_risk_level(health_burden):
    if health_burden < 10:
        return "✅ LOW"
    elif health_burden < 20:
        return "🟡 MODERATE"
    elif health_burden < 30:
        return "🟠 HIGH"
    else:
        return "🚨 CRITICAL"


daily_aqi['Risk_Level'] = daily_aqi['Predicted_Health_Burden_Ensemble'].apply(get_risk_level)


latest_year = daily_aqi['Year'].max()
year_slice = daily_aqi[daily_aqi['Year'] == latest_year]

yearly_summary = year_slice.groupby('State').agg({
    'PM2_5': 'mean',
    'PM10': 'mean',
    'NO2': 'mean',
    'Predicted_Health_Burden_RF': 'mean',
    'Predicted_Health_Burden_GB': 'mean',
    'Predicted_Health_Burden_Ensemble': 'mean',
}).reset_index()

yearly_summary.columns = ['State', 'Avg_PM2_5', 'Avg_PM10', 'Avg_NO2',
                           'Predicted_Health_Burden_RF', 'Predicted_Health_Burden_GB',
                           'Predicted_Health_Burden_Ensemble']
yearly_summary['Risk_Level'] = yearly_summary['Predicted_Health_Burden_Ensemble'].apply(get_risk_level)

print(f"\nSTATE-LEVEL RISK ASSESSMENT ({latest_year} Average)")
print("-" * 80)
print(f"\nTop 10 States by Predicted Health Burden ({latest_year}):\n")
top_risk = yearly_summary.nlargest(10, 'Predicted_Health_Burden_Ensemble')

for idx, (i, row) in enumerate(top_risk.iterrows(), 1):
    print(f"{idx:2d}. {row['State']:20s} | PM2.5: {row['Avg_PM2_5']:6.1f} | "
          f"Risk: {row['Risk_Level']:20s} | Health Burden: {row['Predicted_Health_Burden_Ensemble']:6.1f}")


latest_date = daily_aqi['Date'].max()
latest_data = daily_aqi[daily_aqi['Date'] == latest_date].copy()

print(f"\n\nDAILY RISK MONITORING (Latest Readings)")
print("-" * 80)
print(f"\nData as of: {latest_date.date()}")
print(f"States with readings: {len(latest_data)}\n")

print("States with Highest Predicted Risk:\n")
top_daily = latest_data.nlargest(5, 'Predicted_Health_Burden_Ensemble')[
    ['State', 'PM2_5', 'PM10', 'Temp', 'Predicted_Health_Burden_Ensemble', 'Risk_Level']
]
for idx, (i, row) in enumerate(top_daily.iterrows(), 1):
    print(f"{idx}. {row['State']:20s} | PM2.5: {row['PM2_5']:6.1f} | "
          f"PM10: {row['PM10']:6.1f} | Temp: {row['Temp']:5.1f}°C | Risk: {row['Risk_Level']}")

print("\n\nRISK DISTRIBUTION")
print("-" * 80)
risk_order = ["✅ LOW", "🟡 MODERATE", "🟠 HIGH", "🚨 CRITICAL"]
risk_dist = yearly_summary['Risk_Level'].value_counts().reindex(risk_order, fill_value=0)
print(f"\n{latest_year} Risk Distribution:")
for risk in risk_order:
    count = int(risk_dist[risk])
    pct = (count / len(yearly_summary)) * 100 if len(yearly_summary) else 0
    print(f"  {risk:20s}: {count:3d} states ({pct:5.1f}%)")

#
recommendations_db = {
    "✅ LOW": {
        "vulnerable": ["General population safe"],
        "recommendations": [
            "✓ Outdoor activities are safe",
            "✓ No air quality restrictions",
            "✓ Use standard hygiene measures"
        ]
    },
    "🟡 MODERATE": {
        "vulnerable": ["Children", "Elderly", "People with respiratory conditions"],
        "recommendations": [
            "⚠ Vulnerable groups should limit prolonged outdoor activity",
            "⚠ Use N95 masks for extended outdoor exposure",
            "⚠ Monitor symptoms of respiratory distress",
            "⚠ Keep inhalers/medications readily available"
        ]
    },
    "🟠 HIGH": {
        "vulnerable": ["Asthma patients", "Cardiac patients", "People with COPD"],
        "recommendations": [
            "🔴 All vulnerable groups should avoid outdoor activities",
            "🔴 Mandatory N95/N99 masks for essential outdoor exposure",
            "🔴 Use air purifiers indoors",
            "🔴 Avoid strenuous physical activity",
            "🔴 Hospital standby for vulnerable individuals"
        ]
    },
    "🚨 CRITICAL": {
        "vulnerable": ["Everyone, especially vulnerable groups"],
        "recommendations": [
            "🚨 STAY INDOORS - Air quality hazardous",
            "🚨 Seal all windows and doors",
            "🚨 Use air purifiers + HEPA filters",
            "🚨 INCREASE HOSPITAL ALERT LEVEL",
            "🚨 Emergency medical services on standby",
            "🚨 Contact healthcare provider if symptoms emerge"
        ]
    }
}

print("\n\nVULNERABLE GROUPS & RECOMMENDATIONS (ALL RISK CATEGORIES)")
print("-" * 80)
for risk_level in risk_order:
    states_in_level = yearly_summary[yearly_summary['Risk_Level'] == risk_level]
    count = len(states_in_level)
    print(f"\n{risk_level}  —  {count} state(s)")
    if count > 0:
        example_states = ", ".join(states_in_level['State'].tolist())
        print(f"   States: {example_states}")
    else:
        print("   States: none in this category")

    rec = recommendations_db[risk_level]
    print(f"\n   Vulnerable Groups:")
    for group in rec['vulnerable']:
        print(f"     • {group}")
    print(f"\n   Recommendations:")
    for rec_item in rec['recommendations']:
        print(f"     {rec_item}")
    print("-" * 40)

yearly_summary.to_csv(BASE + 'predictions_yearly.csv', index=False)
latest_data.to_csv(BASE + 'predictions_latest.csv', index=False)

print("\n" + "="*80)
print("RISK ASSESSMENT COMPLETE and data saved as predictions_yearly.csv and predictions_latest.csv")
print("="*80)