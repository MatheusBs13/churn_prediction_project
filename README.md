# Projeto didático — Customer Churn Prediction

Projeto de Machine Learning para estimar a probabilidade de cancelamento (churn) de clientes com dados sintéticos.

## Objetivo
Treinar um classificador, avaliar seu desempenho e gerar uma lista de clientes ordenada por risco estimado.

## Requisitos
- Python 3.10+
- VS Code (opcional)

## Como executar (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/churn_pipeline.py
```

Se o PowerShell bloquear a ativação, você pode executar diretamente:
```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe src/churn_pipeline.py
```

## O que o script faz
1. Gera uma base fictícia de 5.000 clientes (ou lê a base existente em `data/`).
2. Exibe visão geral e taxa de churn.
3. Divide dados em treino e teste de forma estratificada.
4. Imputa dados, padroniza variáveis numéricas e codifica categorias.
5. Treina Random Forest com pesos para classes.
6. Avalia com Accuracy, Precision, Recall, F1, ROC-AUC e matriz de confusão.
7. Gera probabilidades e faixas de risco para clientes no conjunto de teste.
8. Exporta importância de variáveis e salva o modelo.

## Arquivos gerados
- `data/churn_synthetic.csv`
- `outputs/clientes_com_risco.csv`
- `outputs/metricas.txt`
- `outputs/feature_importance.csv`
- `outputs/modelo_churn.pkl`

## Observações de negócio e método
- Os dados são sintéticos e os padrões de churn foram programados para fins de demonstração.
- As faixas Baixo/Médio/Alto (30% e 70%) são limites ilustrativos, não universais.
- `predict_proba` estima probabilidades; não é garantia de cancelamento.
- Importância de variáveis não indica causalidade.
- Em um cenário real, a validação deve incluir análise de custo-benefício, calibragem de probabilidade, teste temporal e avaliação de estratégia de retenção.

## Próximas evoluções
- Comparar Logistic Regression, Random Forest, XGBoost/LightGBM.
- Ajustar threshold com base em custo de falso positivo e falso negativo.
- Usar validação cruzada e/ou divisão temporal.
- Interpretar modelo com SHAP.
- Criar dashboard Power BI e API FastAPI.
