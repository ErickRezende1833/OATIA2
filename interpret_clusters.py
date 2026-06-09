import pandas as pd

def interpret():
    df = pd.read_csv('df_with_clusters.csv')
    
    # Agrupar por cluster e calcular médias das variáveis originais
    analysis = df.groupby('cluster').mean()
    print("Média das características por cluster:")
    print(analysis)
    
    # Contagem por cluster
    counts = df['cluster'].value_counts()
    print("\nQuantidade de instâncias por cluster:")
    print(counts)

if __name__ == "__main__":
    interpret()
