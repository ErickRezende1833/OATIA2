import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

def interpret_clusters(df):
    print("\n" + "="*40)
    print("INTERPRETAÇÃO DOS GRUPOS ENCONTRADOS")
    print("="*40)
    
    # Agrupar por cluster e calcular as médias
    analysis = df.groupby('cluster').agg({
        'age': 'mean',
        'bmi': 'mean',
        'smoker': 'mean',
        'charges': 'mean',
        'region_northeast': 'mean',
        'region_northwest': 'mean',
        'region_southeast': 'mean',
        'region_southwest': 'mean'
    })

    for i, row in analysis.iterrows():
        # Identificar a região predominante
        regions = {
            'Northeast': row['region_northeast'],
            'Northwest': row['region_northwest'],
            'Southeast': row['region_southeast'],
            'Southwest': row['region_southwest']
        }
        regiao_nome = max(regions, key=regions.get)
        
        # Classificar o perfil
        perfil_fumante = "Alta taxa de fumantes" if row['smoker'] > 0.22 else "Baixa taxa de fumantes"
        perfil_custo = "Alto custo" if row['charges'] > 14000 else "Custo médio/baixo"
        perfil_imc = (
            "Baixo Peso" if row['bmi'] < 18.5 else
            "Peso Normal" if row['bmi'] < 25 else
            "Sobrepeso" if row['bmi'] < 30 else
            "Obesidade Grau I" if row['bmi'] < 35 else
            "Obesidade Grau II" if row['bmi'] < 40 else
            "Obesidade Grau III (Mórbida)")
        
        print(f"\nCluster {i} -> Região {regiao_nome}")
        print(f"   Perfil: {perfil_imc} ({row['bmi']:,.2f} kg/m²), {perfil_fumante} ({row['smoker']*100:.1f}%)")
        print(f"   Idade Média: {row['age']:.1f} anos | Custo Médio: US$ {row['charges']:,.2f}")
        print(f"   Resumo: {perfil_custo}")

def perform_clustering(X_scaled_path):
    X_scaled = pd.read_csv(X_scaled_path)
    
    # K-Means com k=4 (conforme análise das regiões)
    k = 4
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    # Visualização com PCA (2D)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=clusters, palette='viridis')
    plt.title(f'Visualização dos Clusters (k={k})')
    plt.savefig('clusters_visualization.png')
    plt.close()
    
    return clusters

if __name__ == "__main__":
    clusters = perform_clustering('X_scaled.csv')
    df_processed = pd.read_csv('df_processed.csv')
    df_processed['cluster'] = clusters
    
    # Chamar a nova função de interpretação
    interpret_clusters(df_processed)
    
    df_processed.to_csv('df_with_clusters.csv', index=False)
    print("\nClusterização concluída e salva em df_with_clusters.csv")