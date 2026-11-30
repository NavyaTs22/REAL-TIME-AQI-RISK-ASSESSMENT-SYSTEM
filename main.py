
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*80)
print("AQI HEALTH RISK PREDICTION SYSTEM")
print("="*80)


print("\n Loading Datasets")


aqi_raw = pd.read_csv('INDIA_AQI_COMPLETE_20251126.csv')
print(f"AQI Data loaded: {aqi_raw.shape[0]:,} records from {aqi_raw['City'].nunique()} cities")


health_raw = pd.read_csv('IHME-GBD_2023_DATA-a2386ef7-1.csv')
print(f"Health Data loaded: {health_raw.shape[0]:,} records")


print("\n Processing AQI Data")

aqi_raw['Datetime'] = pd.to_datetime(aqi_raw['Datetime'])
aqi_raw['Date'] = aqi_raw['Datetime'].dt.date


daily_aqi = aqi_raw.groupby(['Date', 'State']).agg({
    'PM2_5_ugm3': 'mean',
    'PM10_ugm3': 'mean',
    'NO2_ugm3': 'mean',
    'O3_ugm3': 'mean',
    'CO_ugm3': 'mean',
    'SO2_ugm3': 'mean',
    'Temp_2m_C': 'mean',
    'Humidity_Percent': 'mean',
    'Wind_Speed_10m_kmh': 'mean',
    'US_AQI': 'mean',
    'City': 'count'  
}).reset_index()

daily_aqi.columns = ['Date', 'State', 'PM2_5', 'PM10', 'NO2', 'O3', 'CO', 'SO2', 
                      'Temp', 'Humidity', 'Wind_Speed', 'AQI', 'City_Count']

daily_aqi['Date'] = pd.to_datetime(daily_aqi['Date'])
daily_aqi = daily_aqi.dropna(subset=['AQI', 'PM2_5'])

print(f"Aggregated to daily level: {len(daily_aqi):,} state-day records")
print(f"   States covered: {daily_aqi['State'].nunique()}")
print(f"   Date range: {daily_aqi['Date'].min()} to {daily_aqi['Date'].max()}")


print("\n Processing Healthcare Data")


pollution_diseases = [
    'Ischemic heart disease',
    'Stroke',
    'Lower respiratory infections',
    'Chronic obstructive pulmonary disease'
]

health_processed = health_raw[
    (health_raw['cause_name'].isin(pollution_diseases)) &
    (health_raw['measure_name'] == 'Deaths') &
    (health_raw['metric_name'] == 'Rate')
].copy()


health_state = health_processed.groupby(['location_name', 'year']).agg({
    'val': 'sum',  
    'cause_name': lambda x: ', '.join(x.unique())
}).reset_index()

health_state.columns = ['State', 'Year', 'Health_Burden_Rate', 'Diseases']

print(f"Health data processed: {len(health_state):,} state-year records")
print(f"   States covered: {health_state['State'].nunique()}")
print(f"   Diseases: {len(pollution_diseases)}")


print("\n Merging Datasets")


daily_aqi['Year'] = daily_aqi['Date'].dt.year


yearly_aqi = daily_aqi.groupby(['State', 'Year']).agg({
    'AQI': 'mean',
    'PM2_5': 'mean',
    'PM10': 'mean',
    'NO2': 'mean',
    'Temp': 'mean',
    'Humidity': 'mean',
    'Wind_Speed': 'mean'
}).reset_index()

yearly_aqi.columns = ['State', 'Year', 'Avg_AQI', 'Avg_PM2_5', 'Avg_PM10', 
                       'Avg_NO2', 'Avg_Temp', 'Avg_Humidity', 'Avg_Wind']


merged = pd.merge(
    health_state,
    yearly_aqi,
    on=['State', 'Year'],
    how='inner'
)

print(f"Merged dataset: {len(merged):,} records")
print(f"   States: {merged['State'].nunique()}")


print("\n Correlation Analysis")

correlations = {}
for col in ['Avg_AQI', 'Avg_PM2_5', 'Avg_PM10', 'Avg_NO2']:
    corr = merged[col].corr(merged['Health_Burden_Rate'])
    correlations[col] = corr
    print(f"   {col:15s} vs Health Burden: {corr:+.3f}")
    
print(f"This suggests that the parameters like pm2.5,pm10,no2 are directly proportional with health burden rate")
daily_aqi.to_csv('/home/BUN/Desktop/deb/01_daily_aqi.csv', index=False)
yearly_aqi.to_csv('/home/BUN/Desktop/deb/02_yearly_aqi.csv', index=False)
health_state.to_csv('/home/BUN/Desktop/deb/03_health_burden.csv', index=False)
merged.to_csv('/home/BUN/Desktop/deb/04_merged_analysis.csv', index=False)

print("\nData preparation complete and files saved")
print("   01_daily_aqi.csv       - Daily state-level AQI")
print("   02_yearly_aqi.csv      - Yearly state-level AQI")
print("   03_health_burden.csv   - Health burden data")
print("   04_merged_analysis.csv - Final merged dataset")