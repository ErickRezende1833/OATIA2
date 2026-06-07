import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def evaluate_model(y_true, y_pred, label):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    print(f"\nMétricas - {label}:")
    print(f"MAE: {mae:.2f}")
    print(f"MSE: {mse:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²: {r2:.4f}")
    
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}

def run_regressions():
    df = pd.read_csv('df_with_clusters.csv')
    
    # 1. Regressão Global
    X = df.drop(['charges', 'cluster'], axis=1)
    y = df['charges']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model_global = LinearRegression()
    model_global.fit(X_train, y_train)
    y_pred_global = model_global.predict(X_test)
    
    results_global = evaluate_model(y_test, y_pred_global, "Regressão Global")
    
    # 2. Regressão por Cluster
    clusters = df['cluster'].unique()
    results_clusters = {}
    
    for c in clusters:
        df_c = df[df['cluster'] == c]
        X_c = df_c.drop(['charges', 'cluster'], axis=1)
        y_c = df_c['charges']
        
        X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_c, y_c, test_size=0.2, random_state=42)
        
        model_c = LinearRegression()
        model_c.fit(X_train_c, y_train_c)
        y_pred_c = model_c.predict(X_test_c)
        
        results_clusters[c] = evaluate_model(y_test_c, y_pred_c, f"Regressão Cluster {c}")
        
    return results_global, results_clusters

if __name__ == "__main__":
    run_regressions()
