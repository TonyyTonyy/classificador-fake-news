import os
import sys
import json
import pickle
import warnings

import pandas as pd
import matplotlib

from utils.metricas import plotar_curva_k, plotar_matriz_confusao

matplotlib.use("Agg")

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

from utils.terminal import (
    log, secao, sucesso, erro, aviso, info, detalhe, linha
)

from dados.preprocessamento import preprocessar_dataframe, criar_vetorizador
from dados.padrão_linguistico import combinar_features

warnings.filterwarnings("ignore")

# CONFIGURAÇÕES

CAMINHO_DATASET    = "data/dataset_fakenews.csv"
CAMINHO_CONFIG     = "data/dataset_config.json"
CAMINHO_MODELO     = "models/melhor_modelo.pkl"
CAMINHO_VETOR      = "models/vetorizador.pkl"
CAMINHO_CONFIG_OUT = "models/dataset_config.json"
CAMINHO_RESULTADOS = "results/"
SEED = 42

def carregar_config() -> dict:
    padrao = {
        "n_registros":               0,
        "min_palavras":              80,
        "max_palavras":              600,
        "aviso_texto_curto_abaixo_de": 80,
    }

    if not os.path.exists(CAMINHO_CONFIG):
        aviso(
            f"Arquivo de config não encontrado: {CAMINHO_CONFIG}\n"
            "   Execute 'python src/dados/preparar_dataset.py' primeiro.\n"
            "   Usando configuração padrão."
        )
        return padrao

    try:
        with open(CAMINHO_CONFIG, "r", encoding="utf-8") as f:
            config = json.load(f)

        sucesso(f"Config carregada: {config.get('n_registros', '?')} registros | "
                f"janela {config.get('min_palavras', 80)}–{config.get('max_palavras', 600)} palavras")
        return config

    except Exception as e:
        aviso(f"Erro ao ler config: {e} — usando padrão")
        return padrao


def hiperparametros() -> dict:
    return {
        "tfidf": {
            "max_features": 3000,
            "ngram_range":  (1, 3),
            "min_df":       2,
        },
        "lr": {
            "C":            5.0,
            "max_iter":     2000,
            "class_weight": "balanced",
        },
        "nb": {
            "alpha": 0.3,
        },
        "knn_range": range(1, 22),
    }

def carregar_dados(caminho: str) -> pd.DataFrame:
    log(f"Carregando dataset: {caminho}")

    if not os.path.exists(caminho):
        raise FileNotFoundError(
            f"Dataset não encontrado em '{caminho}'.\n"
            "   Execute primeiro: python src/dados/preparar_dataset.py"
        )

    df = pd.read_csv(caminho)

    sucesso(f"Dataset carregado: {len(df)} registros")
    detalhe(f"Colunas: {list(df.columns)}")
    detalhe("Distribuição:")
    for label, count in df["label"].value_counts().items():
        detalhe(f"  {label}: {count} ({count/len(df)*100:.1f}%)")

    n_palavras = df["texto"].str.split().str.len()
    detalhe(f"Palavras/texto — média: {n_palavras.mean():.0f} | "
            f"min: {n_palavras.min()} | max: {n_palavras.max()}")

    return df

def preparar_dados(df: pd.DataFrame):
    log("Iniciando pré-processamento...")
    df = preprocessar_dataframe(df)

    if df["label"].nunique() < 2:
        raise ValueError(
            f"Dataset com apenas uma classe: '{df['label'].unique()[0]}'.\n"
            "   São necessárias as classes Fake e True para treinar."
        )

    X_original = df["texto"]
    X_limpo    = df["texto_limpo"]
    y          = df["label"]

    (
        X_train_orig, X_test_orig,
        X_train,      X_test,
        y_train,      y_test,
    ) = train_test_split(
        X_original, X_limpo, y,
        test_size=0.20,
        random_state=SEED,
        stratify=y,
    )

    sucesso("Divisão treino/teste concluída")
    detalhe(f"Treino : {len(X_train)} amostras")
    detalhe(f"Teste  : {len(X_test)} amostras")
    detalhe(f"Classes: {dict(y_train.value_counts())}")

    return X_train_orig, X_test_orig, X_train, X_test, y_train, y_test

def vetorizar(X_train_orig, X_test_orig, X_train, X_test, params_tfidf: dict):
    log(
        f"Vetorizando textos com TF-IDF "
        f"(max_features={params_tfidf['max_features']}, "
        f"ngram={params_tfidf['ngram_range']}, "
        f"min_df={params_tfidf['min_df']})..."
    )

    vetorizador = criar_vetorizador(
        max_features=params_tfidf["max_features"],
        ngram_range=params_tfidf["ngram_range"],
        min_df=params_tfidf["min_df"],
    )

    X_train_tfidf = vetorizador.fit_transform(X_train)
    X_test_tfidf  = vetorizador.transform(X_test)

    X_train_vec = combinar_features(X_train_tfidf, X_train_orig)
    X_test_vec  = combinar_features(X_test_tfidf,  X_test_orig)

    sucesso("Vetorização concluída")
    detalhe(f"Features TF-IDF      : {X_train_tfidf.shape[1]}")
    detalhe(f"Features linguísticas: 5")
    detalhe(f"Total de features    : {X_train_vec.shape[1]}")

    return X_train_vec, X_test_vec, vetorizador

def calcular_metricas(y_test, y_pred, nome_modelo: str) -> dict:
    acc       = accuracy_score(y_test, y_pred)
    prec_fake = precision_score(y_test, y_pred, pos_label="Fake",
                                average="binary", zero_division=0)
    rec_fake  = recall_score(y_test, y_pred, pos_label="Fake",
                             average="binary", zero_division=0)
    f1_fake   = f1_score(y_test, y_pred, pos_label="Fake",
                         average="binary", zero_division=0)
    f1_macro  = f1_score(y_test, y_pred, average="macro", zero_division=0)

    log(f"Métricas — {nome_modelo}")
    detalhe(f"Accuracy  : {acc:.4f}  ({acc*100:.1f}%)")
    detalhe(f"Precision : {prec_fake:.4f}  ({prec_fake*100:.1f}%)")
    detalhe(f"Recall    : {rec_fake:.4f}  ({rec_fake*100:.1f}%)")
    detalhe(f"F1 Fake   : {f1_fake:.4f}  ({f1_fake*100:.1f}%)")
    detalhe(f"F1 Macro  : {f1_macro:.4f}  ← usado na seleção")

    print(f"\n{classification_report(y_test, y_pred, zero_division=0)}")

    os.makedirs(CAMINHO_RESULTADOS, exist_ok=True)
    plotar_matriz_confusao(y_test, y_pred, nome_modelo, CAMINHO_RESULTADOS)

    return {
        "modelo":    nome_modelo,
        "accuracy":  acc,
        "precision": prec_fake,
        "recall":    rec_fake,
        "f1_score":  f1_macro,
    }

def buscar_melhor_k(X_train_vec, X_test_vec, y_train, y_test, k_range):
    log(f"Buscando melhor k para KNN ({k_range.start} a {k_range.stop - 1})...")

    melhor_k  = 1
    melhor_f1 = 0
    historico  = []

    for k in k_range:
        modelo_k = KNeighborsClassifier(n_neighbors=k, metric="cosine")
        modelo_k.fit(X_train_vec, y_train)
        y_pred = modelo_k.predict(X_test_vec)
        f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        historico.append({"k": k, "f1_score": f1})

        if f1 > melhor_f1:
            melhor_f1 = f1
            melhor_k  = k

    detalhe(f"Melhor k encontrado: {melhor_k}  (F1-macro: {melhor_f1:.4f})")
    plotar_curva_k(historico)

    return melhor_k

def treinar_avaliar_modelos(
    X_train_vec, X_test_vec,
    y_train,     y_test,
    params:      dict,
):
    melhor_k = buscar_melhor_k(
        X_train_vec, X_test_vec, y_train, y_test,
        k_range=params["knn_range"],
    )

    modelos = {
        "Naive Bayes": MultinomialNB(
            alpha=params["nb"]["alpha"],
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=params["lr"]["max_iter"],
            C=params["lr"]["C"],
            random_state=SEED,
            class_weight=params["lr"]["class_weight"],
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=melhor_k,
            metric="cosine",
        ),
    }

    resultados        = []
    modelos_treinados = {}
    total             = len(modelos)

    secao("TREINAMENTO E AVALIAÇÃO DOS MODELOS")

    for i, (nome, modelo) in enumerate(modelos.items(), 1):
        log(f"[{i}/{total}] Treinando: {nome}...")

        modelo.fit(X_train_vec, y_train)
        y_pred = modelo.predict(X_test_vec)

        metricas = calcular_metricas(y_test, y_pred, nome)
        resultados.append(metricas)
        modelos_treinados[nome] = modelo

        sucesso(f"Modelo '{nome}' avaliado")
        linha()

    return resultados, modelos_treinados

def selecionar_melhor_modelo(
    resultados:        list,
    modelos_treinados: dict,
    vetorizador,
    config:            dict,
):
    df_res = pd.DataFrame(resultados).sort_values("f1_score", ascending=False)

    secao("RESULTADO FINAL — COMPARAÇÃO DOS MODELOS")
    print(df_res.to_string(index=False))

    melhor_nome = df_res.iloc[0]["modelo"]
    melhor_f1   = df_res.iloc[0]["f1_score"]
    melhor_acc  = df_res.iloc[0]["accuracy"]

    print()
    sucesso(f"Melhor modelo selecionado: {melhor_nome}")
    detalhe(f"F1-score (macro): {melhor_f1:.4f}")
    detalhe(f"Accuracy        : {melhor_acc:.4f}")

    os.makedirs("models", exist_ok=True)

    with open(CAMINHO_MODELO, "wb") as f:
        pickle.dump(modelos_treinados[melhor_nome], f)

    with open(CAMINHO_VETOR, "wb") as f:
        pickle.dump(vetorizador, f)

    with open(CAMINHO_CONFIG_OUT, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    os.makedirs(CAMINHO_RESULTADOS, exist_ok=True)
    arquivo_csv = f"{CAMINHO_RESULTADOS}resultados_modelos.csv"
    df_res.to_csv(arquivo_csv, index=False)

    log(f"Modelo salvo em      : {CAMINHO_MODELO}")
    log(f"Vetorizador salvo em : {CAMINHO_VETOR}")
    log(f"Config salva em      : {CAMINHO_CONFIG_OUT}")
    log(f"Resultados salvo em  : {arquivo_csv}")

    return melhor_nome, modelos_treinados[melhor_nome]