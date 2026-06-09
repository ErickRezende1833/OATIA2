import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def preprocess_data(file_path):

    df = pd.read_csv(file_path)
    
    # Label Encoding para 'sex' e 'smoker'
    le_sex = LabelEncoder()
    df['sex'] = le_sex.fit_transform(df['sex'])
    
    le_smoker = LabelEncoder()
    df['smoker'] = le_smoker.fit_transform(df['smoker'])
    
    # One-Hot Encoding para 'region'
    df = pd.get_dummies(df, columns=['region'], prefix='region')
    
    # Separar variáveis de entrada (X) e variável alvo (y)
    # A variável alvo é 'charges'
    X = df.drop('charges', axis=1)
    y = df['charges']
    
    # Normalizar os dados para clusterização
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
    
    return df, X, y, X_scaled_df, le_sex, le_smoker

if __name__ == "__main__":
    df, X, y, X_scaled, le_sex, le_smoker = preprocess_data('insurance.csv')
    print("Dados pré-processados com sucesso!")
    print(X_scaled.head())
    X_scaled.to_csv('X_scaled.csv', index=False)
    y.to_csv('y.csv', index=False)
    df.to_csv('df_processed.csv', index=False)
