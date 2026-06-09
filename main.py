import os
import subprocess
import sys

def run_script(script_name):
    print(f"\n{'='*20}")
    print(f"Executando: {script_name}")
    print(f"{'='*20}")
    try:
        result = subprocess.run([sys.executable, script_name], check=True, capture_output=False)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Erro ao executar {script_name}: {e}")
        return False

def main():
    # Verificar se o dataset existe
    dataset_name = 'insurance.csv'
    if not os.path.exists(dataset_name):
        if os.path.exists(os.path.join('upload', dataset_name)):
            dataset_path = os.path.join('upload', dataset_name)
            # Copiar para a raiz para facilitar para os scripts
            import shutil
            shutil.copy(dataset_path, dataset_name)
            print(f"Dataset encontrado na pasta e copiado para a raiz.")
        else:
            print(f"ERRO: Arquivo '{dataset_name}' não encontrado!")
            print("Certifique-se de que o arquivo insurance.csv está na mesma pasta que este script.")
            return

    pipeline = [
        'data_preprocessing.py',
        'clustering.py',
        'regression.py',
        'predict.py'
    ]

    for script in pipeline:
        if not os.path.exists(script):
            print(f"ERRO: Script '{script}' não encontrado na pasta atual.")
            continue
            
        success = run_script(script)
        if not success:
            print(f"\nO pipeline parou devido a um erro no script {script}.")
            break
    else:
        print(f"\n{'='*30}")
        print("PIPELINE CONCLUÍDO COM SUCESSO!")
        print(f"{'='*30}")
        print("Você pode encontrar os gráficos gerados na pasta atual:")
        print("- elbow_method.png")
        print("- clusters_visualization.png")

if __name__ == "__main__":
    main()
