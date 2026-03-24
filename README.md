# Análise de Decomposição de Inadimplência (over30mob3) com Machine Learning

Este projeto implementa uma solução automatizada para a análise de causa raiz de variações na inadimplência de carteiras de crédito, utilizando a técnica de **Decomposição Weight-Rate (Mix vs. Performance)** combinada com **Machine Learning**.

## 🚀 Objetivo

O objetivo principal é identificar por que o indicador de inadimplência (`over30mob3`) variou entre duas safras (M0 e M1), separando o efeito quantitativo (mudança no perfil de concessão/Mix) do efeito qualitativo (piora real de comportamento/Performance).

## 🧠 Diferenciais da v2.0 (Machine Learning)

Diferente das análises tradicionais com segmentos estáticos, esta versão utiliza:
- **Descoberta Automática:** Um modelo de Árvore de Decisão (`DecisionTreeClassifier`) identifica os perfis de maior risco na safra atual.
- **Tuning de Hiperparâmetros:** Utiliza `RandomizedSearchCV` para encontrar a melhor estrutura de árvore, garantindo equilíbrio entre profundidade e generalização.
- **Interpretabilidade de Negócio:** Converte automaticamente as regras técnicas do modelo (incluindo variáveis Dummy) em frases legíveis para gestores de crédito.

## 🛠️ Tecnologias Utilizadas

- **Python 3.x**
- **Pandas & Numpy:** Manipulação e agregação de dados.
- **Scikit-Learn:** Treinamento de modelos e busca de hiperparâmetros.
- **Jupyter Notebook:** Para exploração interativa.

## 📊 Estrutura do Relatório Executivo

O script gera um relatório detalhado contendo:
1. **Variação Total:** Delta absoluto do indicador entre safras.
2. **Resumo da Decomposição:** Atribuição total a Efeito Mix vs. Efeito Performance.
3. **Ranking de Segmentos ML:** Identificação dos Top nichos responsáveis pela piora, com suas respectivas regras de decisão.
4. **Detecção de Outliers:** Identificação de casos atípicos (anomalias de limite/saldo) via método IQR que podem distorcer a média.

## 📁 Arquivos no Repositório

- `analise_over30mob3_v2_ml.py`: Script Python principal pronto para produção/agendamento.
- `analise_over30mob3_v2_ml.ipynb`: Notebook Jupyter para visualização e análise interativa.
- `analise_decomposicao_over30mob3.py`: Versão v1.0 utilizando segmentação multidimensional fixa.

## ⚙️ Como Executar

1. Certifique-se de ter as dependências instaladas (`pip install pandas scikit-learn numpy`).
2. Execute o script principal:
   ```bash
   python analise_over30mob3_v2_ml.py
   ```
