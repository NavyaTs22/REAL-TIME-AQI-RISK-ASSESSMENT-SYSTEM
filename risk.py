import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
     GroupKFold, GroupShuffleSplit,
    GridSearchCV
)
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import pickle
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*80)
print("BUILDING AND TRAINING RISK PREDICTION MODELS")
print("="*80)

BASE = '/home/BUN/Desktop/deb/'

daily_aqi = pd.read_csv(BASE + '01_daily_aqi.csv')
health_state = pd.read_csv(BASE + '03_health_burden.csv')

daily_aqi['Date'] = pd.to_datetime(daily_aqi['Date'])
daily_aqi['Year'] = daily_aqi['Date'].dt.year
daily_aqi['Month'] = daily_aqi['Date'].dt.month

merged_daily = pd.merge(daily_aqi, health_state[['State', 'Year', 'Health_Burden_Rate']],
                         on=['State', 'Year'], how='inner')

print(f"\nExpanded training set: {len(merged_daily):,} rows "
      f"(vs. one row per state-year previously)")
print(f"States: {merged_daily['State'].nunique()}")


merged_daily = merged_daily.sort_values(['State', 'Date'])

for col in ['PM2_5', 'PM10', 'NO2']:
    merged_daily[f'{col}_7d'] = (
        merged_daily.groupby('State')[col]
        .transform(lambda s: s.rolling(7, min_periods=1).mean())
    )

merged_daily['PM_ratio'] = merged_daily['PM2_5'] / merged_daily['PM10'].replace(0, np.nan)
merged_daily['Temp_Humidity'] = merged_daily['Temp'] * merged_daily['Humidity'] / 100

merged_daily = merged_daily.dropna()

feature_cols = [
    'PM2_5', 'PM10', 'NO2', 'Temp', 'Humidity', 'Wind_Speed',
    'PM2_5_7d', 'PM10_7d', 'NO2_7d', 'PM_ratio', 'Temp_Humidity'
]

X = merged_daily[feature_cols].copy()
y = merged_daily['Health_Burden_Rate'].copy()
groups = merged_daily['State'].copy()   

print(f"\nFeatures used: {feature_cols}")


gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
groups_train = groups.iloc[train_idx]

print(f"\nTrain: {len(X_train):,} rows / {groups_train.nunique()} states")
print(f"Test:  {len(X_test):,} rows / {groups.iloc[test_idx].nunique()} states")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
pickle.dump(scaler, open(BASE + 'scaler.pkl', 'wb'))


gkf = GroupKFold(n_splits=5)

candidates = {
    'Ridge': (
        Ridge(),
        {'alpha': [0.1, 1, 5, 10, 20, 50]}
    ),
    'RandomForest': (
        RandomForestRegressor(random_state=42, n_jobs=-1),
        {'n_estimators': [200, 400], 'max_depth': [4, 6, 8], 'min_samples_leaf': [3, 5, 10]}
    ),
    'GradientBoosting': (
        GradientBoostingRegressor(random_state=42),
        {'n_estimators': [100, 200], 'max_depth': [2, 3, 4], 'learning_rate': [0.01, 0.05], 'subsample': [0.7, 0.8]}
    ),
    'ExtraTrees': (
        ExtraTreesRegressor(random_state=42, n_jobs=-1),
        {'n_estimators': [200, 400], 'max_depth': [4, 6, 8], 'min_samples_leaf': [3, 5]}
    ),
}

results = {}
best_estimators = {}

for name, (model, grid) in candidates.items():
    print(f"\nTuning {name} ...")
    gs = GridSearchCV(model, grid, scoring='r2', cv=gkf.split(X_train_scaled, y_train, groups_train),
                       n_jobs=1)
    gs.fit(X_train_scaled, y_train)
    best = gs.best_estimator_
    best_estimators[name] = best

    y_pred = best.predict(X_test_scaled)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'CV_R2': gs.best_score_, 'params': gs.best_params_}
    print(f"  Best params: {gs.best_params_}")
    print(f"  CV R2 (grouped): {gs.best_score_:.4f} | Held-out R2: {r2:.4f} | MAE: {mae:.2f} | RMSE: {rmse:.2f}")

ranked = sorted(results.items(), key=lambda kv: kv[1]['R2'], reverse=True)
top2 = ranked[:2]
print(f"\nTop 2 models by held-out R2: {[n for n, _ in top2]}")

preds = np.mean([best_estimators[n].predict(X_test_scaled) for n, _ in top2], axis=0)
ensemble_r2 = r2_score(y_test, preds)
ensemble_mae = mean_absolute_error(y_test, preds)
print(f"Ensemble R2: {ensemble_r2:.4f} | Ensemble MAE: {ensemble_mae:.2f}")


best_single_name, best_single_stats = ranked[0]
if ensemble_r2 > best_single_stats['R2']:
    print(f"\nSaving ensemble of {[n for n, _ in top2]} as final model")
    pickle.dump(best_estimators[top2[0][0]], open(BASE + 'model_random_forest.pkl', 'wb'))
    pickle.dump(best_estimators[top2[1][0]], open(BASE + 'model_gradient_boosting.pkl', 'wb'))
else:
    print(f"\nSaving {best_single_name} as final model")
    pickle.dump(best_estimators[best_single_name], open(BASE + 'model_random_forest.pkl', 'wb'))
    pickle.dump(best_estimators[best_single_name], open(BASE + 'model_gradient_boosting.pkl', 'wb'))

pd.DataFrame(results).T.to_csv(BASE + 'model_comparison_improved.csv')

print("\n" + "="*80)
print("MODEL BUILDING TERMINATES HERE")
print("="*80)
print(f"\nBest held-out R2 achieved: {max(ensemble_r2, best_single_stats['R2']):.4f}")
