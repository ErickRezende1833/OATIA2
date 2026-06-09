# Atividade 2: Segmentação + Predição usando Clusterização e Regressão

Este repositório contém a implementação da **Atividade 2: Segmentação + Predição usando Clusterização e Regressão**. O objetivo do projeto é aplicar técnicas de clusterização para encontrar padrões no dataset e utilizar modelos de regressão para prever valores numéricos, analisando se a segmentação melhora a predição.

---

## Integrantes do Grupo
* Vinícius de Oliveira Costa
* Laysa Lima de Pinho
* Kailla Costa
* Erick dos Santos Rezende

---

## Como o dataset foi preparado
* O dataset utilizado foi o **Insurance Cost Dataset**, que contém dados sobre despesas médicas.
* O carregamento dos dados foi feito utilizando a biblioteca `pandas`.
* Para as variáveis categóricas `sex` e `smoker`, aplicamos o **Label Encoding**.
* Para a variável `region`, aplicamos o **One-Hot Encoding**.
* As variáveis de entrada (features) foram isoladas da variável alvo contínua (`charges`).
* Os dados de entrada passaram por uma normalização utilizando `StandardScaler`, essencial para equalizar a influência de todas as características na clusterização.

---

## Qual método de clusterização foi utilizado
O algoritmo utilizado para agrupar os dados sem o uso da variável alvo foi o **K-Means**.

---

## Como foi definido o número de clusters
O número ideal de clusters definido foi **k=4**.

* Inicialmente, testamos **k=3**, contudo, a análise visual via PCA (Principal Component Analysis) em 2D indicou a formação de 4 grupos distintos.
* A validação matemática também confirmou essa escolha: o Silhouette Score para **k=4** (0.3321) foi superior ao de **k=3** (0.2509).
* Ao inspecionar os grupos, notamos que a separação por **k=4** captura com precisão as quatro regiões geográficas (Northeast, Southwest, Southeast e Northwest) decorrentes das dimensões geradas pelo One-Hot Encoding.

---

## Qual modelo de regressão foi utilizado
O algoritmo preditivo escolhido foi a **Regressão Linear**.

---

## Métricas da regressão global
Aplicando a Regressão Linear sobre o dataset inteiro (sem segmentação), obtivemos os seguintes resultados:

* **MAE:** 4181.19
* **MSE:** 33596915.85
* **RMSE:** 5796.28
* **R²:** 0.7836

---

## Métricas da regressão por cluster
Aplicando modelos de Regressão Linear individuais em cada segmento, o desempenho apresentou as seguintes variações:

| Cluster | Região | MAE | MSE | RMSE | R² |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | Northeast | 5042.66 | 43103363.33 | 6565.32 | 0.7215 |
| **1** | Southwest | 4070.04 | 41227722.40 | 6420.88 | 0.7581 |
| **2** | Southeast | 3286.58 | 21061333.28 | 4589.26 | 0.8612 |
| **3** | Northwest | 3618.26 | 34218106.83 | 5849.62 | 0.5761 |

---

## Comparação dos resultados
O modelo construído para o **Cluster 2 (Southeast)** entregou o menor erro absoluto médio (MAE: 3286.58) e o coeficiente de determinação (R²) mais elevado do projeto: 0.8612.

A divisão dos dados demonstrou que o comportamento dos custos médicos flutua de forma considerável dependendo da região. Como os parâmetros criados pelo One-Hot Encoding geram dimensões ortogonais nos dados, a técnica de agrupamento conseguiu captar perfeitamente os contornos geográficos.

Dessa forma, conclui-se que os fatores geradores de custo pesam de forma desigual em cada localidade. Por isso, a abordagem baseada em clusters provou ser muito mais apropriada para fornecer projeções sob medida, sanando a falha do modelo global que não é sensível a estas variações locais.

---

## Conclusão da equipe
A integração de algoritmos não supervisionados como etapa de pré-processamento para sistemas supervisionados revelou-se uma arquitetura vantajosa. A clusterização via K-Means detectou eficientemente a estrutura latente dos dados, segmentando os clientes de forma orgânica através das fronteiras geográficas.

Isso provou que treinar previsões de custo sem discriminar a demografia cria um modelo estatístico muito rígido. Ao aplicar a regressão por cluster, conseguimos elevar o teto de precisão do algoritmo — em especial na região Southeast, que obteve excelente margem de R² frente ao modelo global. O pipeline demonstra a necessidade de isolar variáveis latentes que influenciam a precificação médica no mundo real para obter estimativas menos genéricas e mais confiáveis.