import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression

def train_and_save_models():
    
    df = pd.read_csv('insurance.csv')
    
    # Preprocessamento
    le_sex = LabelEncoder()
    df['sex'] = le_sex.fit_transform(df['sex'])
    le_smoker = LabelEncoder()
    df['smoker'] = le_smoker.fit_transform(df['smoker'])
    
    # Guardar colunas originais para One-Hot
    regions = ['northeast', 'northwest', 'southeast', 'southwest']
    
    df_processed = pd.get_dummies(df, columns=['region'], prefix='region')
    
    X = df_processed.drop('charges', axis=1)
    y = df_processed['charges']
    
    # Normalização
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Clusterização (com k-4)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    df_processed['cluster'] = clusters
    
    # Treinar Modelos por Cluster
    models = {}
    for c in range(4):
        df_c = df_processed[df_processed['cluster'] == c]
        X_c = df_c.drop(['charges', 'cluster'], axis=1)
        y_c = df_c['charges']
        model = LinearRegression()
        model.fit(X_c, y_c)
        models[c] = model
        
    # Salvar artefatos
    joblib.dump(le_sex, 'le_sex.joblib')
    joblib.dump(le_smoker, 'le_smoker.joblib')
    joblib.dump(scaler, 'scaler.joblib')
    joblib.dump(kmeans, 'kmeans.joblib')
    joblib.dump(models, 'cluster_models.joblib')
    joblib.dump(X.columns.tolist(), 'feature_columns.joblib')
    
    print("Modelos treinados e salvos com sucesso (k=4).")

def predict_new_data(age, sex, bmi, children, smoker, region):
    # Carregar artefatos
    le_sex = joblib.load('le_sex.joblib')
    le_smoker = joblib.load('le_smoker.joblib')
    scaler = joblib.load('scaler.joblib')
    kmeans = joblib.load('kmeans.joblib')
    models = joblib.load('cluster_models.joblib')
    feature_columns = joblib.load('feature_columns.joblib')
    
    # Criar DataFrame com novos dados
    input_data = pd.DataFrame([[age, sex, bmi, children, smoker, region]], 
                             columns=['age', 'sex', 'bmi', 'children', 'smoker', 'region'])
    
    # Encoding
    input_data['sex'] = le_sex.transform(input_data['sex'])
    input_data['smoker'] = le_smoker.transform(input_data['smoker'])
    
    # One-Hot Encoding manual para garantir colunas corretas
    for reg in ['northeast', 'northwest', 'southeast', 'southwest']:
        input_data[f'region_{reg}'] = 1 if region == reg else 0
    
    input_data = input_data.drop('region', axis=1)
    
    # Garantir ordem das colunas
    input_data = input_data[feature_columns]
    
    # Escalonamento
    input_data_scaled = scaler.transform(input_data)
    
    # Identificar Cluster
    cluster = kmeans.predict(input_data_scaled)[0]
    
    # Predição
    prediction = models[cluster].predict(input_data)[0]
    
    print(f"\n--- Resultado da Predição ---")
    print(f"Cluster identificado: {cluster}")
    print(f"Custo previsto: US$ {prediction:,.2f}")
    
    return cluster, prediction

if __name__ == "__main__":
    # treinamento com k=4
    train_and_save_models()
    print("Exemplo da Atividade:")
    predict_new_data(age=40, sex='male', bmi=30, children=2, smoker='yes', region='northwest')
