# Análise e Classificação de Risco de Crédito ("Bom Pagador")

Projeto de análise exploratória de dados e classificação preditiva em Python para identificar perfis de clientes com maior probabilidade de serem bons pagadores a partir da base `dados_bom_pagador.csv`.

## Contexto e Objetivo
Em operações de crédito, avaliar corretamente o risco de inadimplência ajuda a equilibrar aprovação de clientes e mitigação de perdas. Este projeto explora o comportamento das variáveis em relação à variável alvo (`Bom_Pagador`) e treina um modelo interpretável de **Árvore de Decisão** para classificação binária.

## Estrutura do Repositório
* Notebook principal de análise e modelagem em Python (`.ipynb`)
* Módulo auxiliar `aed.py` (para cálculo de *Information Value* e análise bivariada)
* Base de dados `dados_bom_pagador.csv`
* lista de bibliotecas do Python `requirements.txt`

## Estrutura da Análise
1. **Exploração Inicial e Distribuição:** Inspeção de tipos de dados, estatísticas descritivas (`df.info()`, `df.describe()`), distribuição da variável `Bom_Pagador` e gráficos exploratórios (`pairplot`, distribuição).
2. **Análise de Information Value (IV) e Bivariada:** Avaliação do poder preditivo das variáveis e análise bivariada (incluindo *odds* para variáveis como `Idade`) utilizando o módulo `aed`.
3. **Pré-processamento e Separação de Dados:** Criação da variável alvo binária (`Target`, onde `1` representa bom pagador e `0` representa mau pagador), codificação de variáveis categóricas via `pd.get_dummies()`, remoção das colunas originais de `Bom_Pagador` para evitar vazamento de informação e divisão treino/teste (`80%` treino / `20%` teste, `random_state=42`).
4. **Modelagem e Avaliação:** Treinamento de um `DecisionTreeClassifier` (`max_depth=3`, `random_state=42`), visualização gráfica da árvore e avaliação no conjunto de teste com `accuracy_score` e `classification_report`.

## Resultados (Conjunto de Teste — 20 amostras)
* **Acurácia:** `0.65` (65%)
* **Classe `1` — Bom pagador (`support = 12`):** Precision `0.67` | Recall `0.83` | F1-score `0.74`
* **Classe `0` — Mal pagador (`support = 8`):** Precision `0.60` | Recall `0.38` | F1-score `0.46`
* **Médias:** Macro avg F1 `0.60` | Weighted avg F1 `0.63`

## Tecnologias Utilizadas
* **Linguagem:** Python
* **Manipulação de Dados:** `pandas`, `numpy`
* **Visualização:** `matplotlib`, `seaborn`
* **Estatística e Modelagem:** `statsmodels`, `scikit-learn` (`DecisionTreeClassifier`, `train_test_split`, `accuracy_score`, `classification_report`)
* **Análise de IV:** `aed`

## Limitações e Próximos Passos
* O conjunto de teste possui tamanho reduzido (`20` registros), o que torna as métricas sensíveis a poucas observações.
* Testar diferentes profundidades (`max_depth` em `3`, `4` e `5`) e avaliar a matriz de confusão considerando o impacto de aprovar um mau pagador (*falso positivo* na classe `1`) versus recusar um bom pagador.
* Incluir um `requirements.txt` para facilitar a instalação das bibliotecas em novos ambientes.
