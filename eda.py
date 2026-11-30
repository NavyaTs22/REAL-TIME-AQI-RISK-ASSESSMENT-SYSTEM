import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

print("\n" + "="*80)
print("EXPLORATORY DATA ANALYSIS")
print("="*80)


daily_aqi = pd.read_csv('/home/BUN/Desktop/deb/01_daily_aqi.csv')
yearly_aqi = pd.read_csv('/home/BUN/Desktop/deb/02_yearly_aqi.csv')
health = pd.read_csv('/home/BUN/Desktop/deb/03_health_burden.csv')
merged = pd.read_csv('/home/BUN/Desktop/deb/04_merged_analysis.csv')

daily_aqi['Date'] = pd.to_datetime(daily_aqi['Date'])


print("\n AIR QUALITY STATISTICS (Daily Level)")
print("-" * 80)
print(f"Total Records: {len(daily_aqi):,}")
print(f"Date Range: {daily_aqi['Date'].min().date()} to {daily_aqi['Date'].max().date()}")
print(f"States Covered: {daily_aqi['State'].nunique()}")
print(f"Days Covered: {(daily_aqi['Date'].max() - daily_aqi['Date'].min()).days}")

print("\n AQI Statistics:")
print(f"  Mean AQI:    {daily_aqi['AQI'].mean():.1f}")
print(f"  Median AQI:  {daily_aqi['AQI'].median():.1f}")
print(f"  Std Dev:     {daily_aqi['AQI'].std():.1f}")
print(f"  Min:         {daily_aqi['AQI'].min():.1f}")
print(f"  Max:         {daily_aqi['AQI'].max():.1f}")

print("\n PM2.5 Statistics (μg/m³):")
print(f"  Mean:        {daily_aqi['PM2_5'].mean():.1f}")
print(f"  Median:      {daily_aqi['PM2_5'].median():.1f}")
print(f"  Std Dev:     {daily_aqi['PM2_5'].std():.1f}")
print(f"  Min:         {daily_aqi['PM2_5'].min():.1f}")
print(f"  Max:         {daily_aqi['PM2_5'].max():.1f}")


aqi_categories = {
    'Good (0-50)': (daily_aqi['AQI'] <= 50).sum(),
    'Moderate (51-100)': ((daily_aqi['AQI'] > 50) & (daily_aqi['AQI'] <= 100)).sum(),
    'Unhealthy for Sensitive (101-150)': ((daily_aqi['AQI'] > 100) & (daily_aqi['AQI'] <= 150)).sum(),
    'Unhealthy (151-200)': ((daily_aqi['AQI'] > 150) & (daily_aqi['AQI'] <= 200)).sum(),
    'Very Unhealthy (201-300)': ((daily_aqi['AQI'] > 200) & (daily_aqi['AQI'] <= 300)).sum(),
    'Hazardous (300+)': (daily_aqi['AQI'] > 300).sum()
}

print("\n AQI Category Distribution")
for category, count in aqi_categories.items():
    pct = (count / len(daily_aqi)) * 100
    print(f"  {category:40s}: {count:6,} ({pct:5.1f}%)")


print("\n\n HEALTH BURDEN STATISTICS")
print("-" * 80)
print(f"Total Records: {len(health):,}")
print(f"States: {health['State'].nunique()}")

print("\nHealth Burden Rate (Deaths per 100,000):")
print(f"  Mean:   {health['Health_Burden_Rate'].mean():.1f}")
print(f"  Median: {health['Health_Burden_Rate'].median():.1f}")
print(f"  Range:  {health['Health_Burden_Rate'].min():.1f} - {health['Health_Burden_Rate'].max():.1f}")

print("\nTop 10 States by Health Burden:")
top_states = health.groupby('State')['Health_Burden_Rate'].mean().nlargest(10)
for i, (state, rate) in enumerate(top_states.items(), 1):
    print(f"  {i:2d}. {state:20s}: {rate:7.1f}")


print("\n\n STATE-LEVEL ANALYSIS (Yearly)")
print("-" * 80)
print(f"Total State-Year Records: {len(yearly_aqi):,}")

print("\nTop 10 States by Average AQI:")
top_aqi_states = yearly_aqi.groupby('State')['Avg_AQI'].mean().nlargest(10)
for i, (state, aqi) in enumerate(top_aqi_states.items(), 1):
    print(f"  {i:2d}. {state:20s}: {aqi:7.1f}")

print("\nTop 10 States by Average PM2.5:")
top_pm25_states = yearly_aqi.groupby('State')['Avg_PM2_5'].mean().nlargest(10)
for i, (state, pm25) in enumerate(top_pm25_states.items(), 1):
    print(f"  {i:2d}. {state:20s}: {pm25:7.1f} μg/m³")


print("\n\n TEMPORAL ANALYSIS")
print("-" * 80)

daily_aqi['Month'] = daily_aqi['Date'].dt.month
daily_aqi['Season'] = daily_aqi['Month'].map({
    12: 'Winter', 1: 'Winter', 2: 'Winter',
    3: 'Spring', 4: 'Spring', 5: 'Spring',
    6: 'Summer', 7: 'Summer', 8: 'Summer',
    9: 'Fall', 10: 'Fall', 11: 'Fall'
})

print("\nAQI by Season:")
for season in ['Winter', 'Spring', 'Summer', 'Fall']:
    season_data = daily_aqi[daily_aqi['Season'] == season]
    print(f"  {season:10s}: AQI={season_data['AQI'].mean():6.1f} "
          f"PM2.5={season_data['PM2_5'].mean():6.1f} μg/m³")


print("\n\nMERGED DATA STATISTICS")
print("-" * 80)
print(f"Total Records: {len(merged):,}")
print(f"States: {merged['State'].nunique()}")


print("\nGenerating Visualizations and saving it")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle(' Air Quality & Health Analysis', fontsize=16, fontweight='bold')

#AQI Distribution
axes[0, 0].hist(daily_aqi['AQI'], bins=50, color='skyblue', edgecolor='black', alpha=0.7)
axes[0, 0].axvline(daily_aqi['AQI'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {daily_aqi["AQI"].mean():.1f}')
axes[0, 0].set_xlabel('AQI Level')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].set_title('AQI Distribution')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

#PM2.5 Distribution
axes[0, 1].hist(daily_aqi['PM2_5'], bins=50, color='coral', edgecolor='black', alpha=0.7)
axes[0, 1].axvline(daily_aqi['PM2_5'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {daily_aqi["PM2_5"].mean():.1f}')
axes[0, 1].set_xlabel('PM2.5 (μg/m³)')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].set_title('PM2.5 Distribution')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

#Seasonal AQI
seasonal_data = daily_aqi.groupby('Season')['AQI'].apply(list)
seasons_order = ['Winter', 'Spring', 'Summer', 'Fall']
seasonal_data = [daily_aqi[daily_aqi['Season'] == s]['AQI'].values for s in seasons_order]
bp = axes[0, 2].boxplot(seasonal_data, labels=seasons_order, patch_artist=True)
for patch in bp['boxes']:
    patch.set_facecolor('lightblue')
axes[0, 2].set_ylabel('AQI Level')
axes[0, 2].set_title('AQI by Season')
axes[0, 2].grid(True, alpha=0.3)

#AQI vs Health Burden Correlation
axes[1, 0].scatter(merged['Avg_AQI'], merged['Health_Burden_Rate'], alpha=0.6, s=100, color='purple')
z = np.polyfit(merged['Avg_AQI'].dropna(), merged['Health_Burden_Rate'].dropna(), 1)
p = np.poly1d(z)
x_line = np.linspace(merged['Avg_AQI'].min(), merged['Avg_AQI'].max(), 100)
axes[1, 0].plot(x_line, p(x_line), "r--", linewidth=2, label=f'r={merged["Avg_AQI"].corr(merged["Health_Burden_Rate"]):.3f}')
axes[1, 0].set_xlabel('Average AQI')
axes[1, 0].set_ylabel('Health Burden Rate')
axes[1, 0].set_title('AQI vs Health Burden')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

#M2.5 vs Health Burden
axes[1, 1].scatter(merged['Avg_PM2_5'], merged['Health_Burden_Rate'], alpha=0.6, s=100, color='orange')
z = np.polyfit(merged['Avg_PM2_5'].dropna(), merged['Health_Burden_Rate'].dropna(), 1)
p = np.poly1d(z)
x_line = np.linspace(merged['Avg_PM2_5'].min(), merged['Avg_PM2_5'].max(), 100)
axes[1, 1].plot(x_line, p(x_line), "r--", linewidth=2, label=f'r={merged["Avg_PM2_5"].corr(merged["Health_Burden_Rate"]):.3f}')
axes[1, 1].set_xlabel('Average PM2.5 (μg/m³)')
axes[1, 1].set_ylabel('Health Burden Rate')
axes[1, 1].set_title('PM2.5 vs Health Burden')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

#Time Series of AQI
daily_avg = daily_aqi.groupby('Date')['AQI'].mean()
axes[1, 2].plot(daily_avg.index, daily_avg.values, linewidth=1, alpha=0.7, color='green')
axes[1, 2].fill_between(daily_avg.index, daily_avg.values, alpha=0.3, color='green')
axes[1, 2].set_xlabel('Date')
axes[1, 2].set_ylabel('AQI Level')
axes[1, 2].set_title('AQI Trend Over Time')
axes[1, 2].grid(True, alpha=0.3)
plt.setp(axes[1, 2].xaxis.get_majorticklabels(), rotation=45)

plt.tight_layout()
plt.savefig('/home/BUN/Desktop/deb/01_exploratory_analysis.png', dpi=300, bbox_inches='tight')
plt.close()
print("-" * 80)
print(" EXPLORATORY ANALYSIS COMPLETE")
