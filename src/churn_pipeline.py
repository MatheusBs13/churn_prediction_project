"""
Projeto didático: previsão de churn com dados sintéticos.
Execução:
    pip install -r requirements.txt
    python src/churn_pipeline.py

Gera:
    data/churn_synthetic.csv
    outputs/clientes_com_risco.csv
    outputs/metricas.txt
    outputs/feature_importance.csv
    outputs/modelo_churn.pkl
"""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_score, recall_score, f1_score, accuracy_score
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)
RANDOM_STATE = 42

def generate_synthetic_data(n=5000, seed=42):
    """Cria uma base fictícia com fatores que influenciam churn."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, n)
    monthly_charges = np.clip(rng.normal(75, 25, n), 20, 150).round(2)
    contract = rng.choice(["Mensal", "1 ano", "2 anos"], n, p=[0.55, 0.28, 0.17])
    internet = rng.choice(["Fibra", "DSL", "Sem internet"], n, p=[0.52, 0.32, 0.16])
    support = rng.choice(["Sim", "Não"], n, p=[0.42, 0.58])
    payment = rng.choice(["Débito automático", "Cartão", "Boleto"], n, p=[0.35, 0.30, 0.35])
    complaints = rng.poisson(0.65, n)
    usage = np.clip(rng.normal(85, 30, n), 5, 180).round(1)
    late_payments = rng.poisson(0.35, n)

    # Probabilidade simulada: contratos mensais, poucos meses de casa,
    # reclamações, atrasos e falta de suporte aumentam o risco.
    logit = (
        -2.0
        + 0.75 * (contract == "Mensal")
        + 0.35 * (contract == "1 ano")
        - 0.035 * tenure
        + 0.40 * (support == "Não")
        + 0.30 * (internet == "Fibra")
        + 0.32 * complaints
        + 0.42 * late_payments
        + 0.006 * (monthly_charges - 75)
        - 0.008 * (usage - 85)
        + 0.25 * (payment == "Boleto")
    )
    probability = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, probability)

    return pd.DataFrame({
        "customer_id": [f"C{idx:05d}" for idx in range(1, n + 1)],
        "tenure": tenure,
        "monthly_charges": monthly_charges,
        "contract": contract,
        "internet_service": internet,
        "tech_support": support,
        "payment_method": payment,
        "complaints": complaints,
        "usage_monthly": usage,
        "late_payments": late_payments,
        "churn": churn
    })

def main():
    data_path = DATA_DIR / "churn_synthetic.csv"
    if data_path.exists():
        df = pd.read_csv(data_path)
        print(f"Usando dataset existente: {data_path}")
    else:
        df = generate_synthetic_data()
        df.to_csv(data_path, index=False)
        print(f"Dataset sintético criado: {data_path}")

    print("\n--- VISÃO GERAL ---")
    print("Dimensões:", df.shape)
    print("\nTaxa de churn (%):", round(df["churn"].mean() * 100, 2))
    print("\nChurn por contrato:")
    print((df.groupby("contract")["churn"].mean() * 100).round(2))

    # Separação de identificador, variáveis explicativas e alvo
    customer_ids = df["customer_id"]
    X = df.drop(columns=["customer_id", "churn"])
    y = df["churn"]

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessing = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X, y, customer_ids, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    print("\n--- AVALIAÇÃO DO MODELO (TESTE) ---")
    print(classification_report(y_test, pred, digits=3, zero_division=0))
    print("Matriz de confusão:\n", confusion_matrix(y_test, pred))
    print("ROC-AUC:", round(roc_auc_score(y_test, prob), 4))

    # Classificação de risco baseada em faixas didáticas
    risk = np.select(
        [prob >= 0.70, prob >= 0.30],
        ["Alto", "Médio"],
        default="Baixo"
    )
    scored = X_test.copy()
    scored.insert(0, "customer_id", ids_test.to_numpy())
    scored["probabilidade_churn"] = prob
    scored["risco"] = risk
    scored["churn_previsto_threshold_050"] = pred
    scored = scored.sort_values("probabilidade_churn", ascending=False)
    scored.to_csv(OUT_DIR / "clientes_com_risco.csv", index=False)

    # Importância de variáveis para Random Forest (indicador exploratório, não causal)
    fitted_pre = model.named_steps["preprocessing"]
    feature_names = fitted_pre.get_feature_names_out()
    importances = model.named_steps["classifier"].feature_importances_
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False)
    importance_df.to_csv(OUT_DIR / "feature_importance.csv", index=False)

    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, prob),
        "churn_rate_dataset": y.mean(),
    }
    with open(OUT_DIR / "metricas.txt", "w", encoding="utf-8") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v:.4f}\n")
        f.write("\nRelatório de classificação:\n")
        f.write(classification_report(y_test, pred, digits=3, zero_division=0))
        f.write("\nMatriz de confusão:\n")
        f.write(str(confusion_matrix(y_test, pred)))

    with open(OUT_DIR / "modelo_churn.pkl", "wb") as f:
        pickle.dump(model, f)

    print("\n--- TOP 10 VARIÁVEIS ---")
    print(importance_df.head(10).to_string(index=False))
    print("\nArquivos gerados em outputs/: clientes_com_risco.csv, metricas.txt, feature_importance.csv, modelo_churn.pkl")
    print("\n--- AMOSTRA DE CLIENTES EM RISCO ---")
    print(scored[["customer_id", "probabilidade_churn", "risco"]].head(10).to_string(index=False))

if __name__ == "__main__":
    main()
