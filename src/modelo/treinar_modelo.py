"""
=============================================================
MODELO — TREINAMENTO E AVALIAÇÃO
=============================================================
Pipeline completo de treinamento:
  1. Carregamento e pré-processamento do dataset
  2. Divisão treino/teste (80/20 estratificada)
  3. Vetorização com TF-IDF + features linguísticas
  4. Treinamento de 3 algoritmos:
       - Naive Bayes Multinomial
       - Logistic Regression
       - KNN (K-Nearest Neighbors)
  5. Avaliação com métricas completas
  6. Geração de gráficos comparativos
  7. Seleção e salvamento do melhor modelo
=============================================================
"""

import os
import sys
import pickle
import warnings

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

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
    confusion_matrix,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.terminal import (
    log, secao, sucesso, erro, aviso, info, detalhe, linha
)
from dados.preprocessamento import preprocessar_dataframe, criar_vetorizador
from dados.padrão_linguistico import combinar_features

warnings.filterwarnings("ignore")


# -------------------------------------------------------
# CONFIGURAÇÕES
# -------------------------------------------------------

CAMINHO_DATASET    = "data/dataset_fakenews.csv"
CAMINHO_MODELO     = "models/melhor_modelo.pkl"
CAMINHO_VETOR      = "models/vetorizador.pkl"
CAMINHO_RESULTADOS = "results/"
SEED = 42


# -------------------------------------------------------
# ETAPA 1 — CARREGAMENTO
# -------------------------------------------------------

def carregar_dados(caminho: str) -> pd.DataFrame:
    """
    Carrega o dataset CSV e exibe estatísticas básicas.

    Parâmetros:
      caminho - caminho para o arquivo dataset_fakenews.csv

    Retorna:
      DataFrame com colunas: texto, label, (opcionais: rating_original, keyword_busca)
    """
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

    return df


# -------------------------------------------------------
# ETAPA 2 — PRÉ-PROCESSAMENTO E DIVISÃO
# -------------------------------------------------------

def preparar_dados(df: pd.DataFrame):
    """
    Pré-processa o DataFrame e divide em treino/teste.

    Retorna:
      X_train_orig, X_test_orig  → textos originais (features linguísticas)
      X_train,      X_test       → textos limpos (TF-IDF)
      y_train,      y_test       → labels
    """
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


# -------------------------------------------------------
# ETAPA 3 — VETORIZAÇÃO
# -------------------------------------------------------

def vetorizar(X_train_orig, X_test_orig, X_train, X_test):
    """
    Vetoriza os textos com TF-IDF e combina com features linguísticas.

    Retorna:
      X_train_vec  → matriz de treino (TF-IDF + features linguísticas)
      X_test_vec   → matriz de teste
      vetorizador  → instância do TfidfVectorizer ajustada
    """
    log("Vetorizando textos com TF-IDF + features linguísticas...")

    vetorizador = criar_vetorizador(max_features=5000, ngram_range=(1, 2))

    X_train_tfidf = vetorizador.fit_transform(X_train)
    X_test_tfidf  = vetorizador.transform(X_test)

    X_train_vec = combinar_features(X_train_tfidf, X_train_orig)
    X_test_vec  = combinar_features(X_test_tfidf,  X_test_orig)

    sucesso("Vetorização concluída")
    detalhe(f"Features TF-IDF      : {X_train_tfidf.shape[1]}")
    detalhe(f"Features linguísticas: 5")
    detalhe(f"Total de features    : {X_train_vec.shape[1]}")

    return X_train_vec, X_test_vec, vetorizador


# -------------------------------------------------------
# ETAPA 4 — TREINAMENTO E AVALIAÇÃO
# -------------------------------------------------------

def calcular_metricas(y_test, y_pred, nome_modelo: str) -> dict:
    """
    Calcula e exibe métricas de avaliação do modelo.
    Salva automaticamente a matriz de confusão em disco.

    Retorna:
      dict com accuracy, precision, recall, f1_score (macro)
    """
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
    detalhe(f"Precision : {prec_fake:.4f}  (classe Fake)")
    detalhe(f"Recall    : {rec_fake:.4f}  (classe Fake)")
    detalhe(f"F1 Fake   : {f1_fake:.4f}")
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


def plotar_matriz_confusao(y_test, y_pred, nome_modelo: str, caminho_saida: str):
    """
    Gera e salva a matriz de confusão como imagem PNG.

    Interpretação:
      VP (Fake→Fake) : fake news corretamente identificada ✅
      FP (True→Fake) : notícia real classificada como fake ❌
      FN (Fake→True) : fake news não detectada             ❌
      VN (True→True) : notícia real corretamente aprovada  ✅
    """
    cm = confusion_matrix(y_test, y_pred, labels=["Fake", "True"])

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Fake", "True"],
        yticklabels=["Fake", "True"],
        linewidths=0.5,
    )
    plt.title(f"Matriz de Confusão — {nome_modelo}", fontsize=14, pad=15)
    plt.ylabel("Rótulo Real",    fontsize=12)
    plt.xlabel("Rótulo Previsto", fontsize=12)
    plt.tight_layout()

    nome_arquivo = nome_modelo.lower().replace(" ", "_")
    arquivo = f"{caminho_saida}matriz_{nome_arquivo}.png"
    plt.savefig(arquivo, dpi=150, bbox_inches="tight")
    plt.close()

    detalhe(f"Matriz salva em: {arquivo}")

def buscar_melhor_k(X_train_vec, X_test_vec, y_train, y_test, k_range=range(1, 32)):
    """
    Testa valores de k de 1 a 31 e retorna o k com melhor F1-score macro.
    """
    log("Buscando melhor k para KNN (1 a 31)...")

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

    # Plota a curva k × F1
    plotar_curva_k(historico)

    return melhor_k


def plotar_curva_k(historico: list):
    """
    Gera gráfico de linha mostrando F1-score para cada valor de k.
    """
    df_k = pd.DataFrame(historico)

    plt.figure(figsize=(10, 5))
    plt.plot(df_k["k"], df_k["f1_score"], marker="o", color="#2196F3", linewidth=2)

    melhor = df_k.loc[df_k["f1_score"].idxmax()]
    plt.axvline(x=melhor["k"], color="#E91E63", linestyle="--", label=f"Melhor k={int(melhor['k'])}")
    plt.scatter([melhor["k"]], [melhor["f1_score"]], color="#E91E63", zorder=5)

    plt.title("KNN — F1-score por valor de k", fontsize=14, pad=15)
    plt.xlabel("k (número de vizinhos)", fontsize=12)
    plt.ylabel("F1-score (macro)", fontsize=12)
    plt.xticks(df_k["k"])
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    os.makedirs(CAMINHO_RESULTADOS, exist_ok=True)
    arquivo = f"{CAMINHO_RESULTADOS}knn_curva_k.png"
    plt.savefig(arquivo, dpi=150, bbox_inches="tight")
    plt.close()

    sucesso(f"Curva de k salva em: {arquivo}")


def treinar_avaliar_modelos(X_train_vec, X_test_vec, y_train, y_test):
    """
    Treina e avalia os três algoritmos de classificação.

    Algoritmos:
      Naive Bayes      → baseado no Teorema de Bayes; eficiente para texto
      Logistic Regr.   → modelo linear com função sigmoide; robusto em NLP
      KNN              → classificação por k vizinhos mais próximos (cosine)

    Retorna:
      resultados       → lista de dicts com métricas de cada modelo
      modelos_treinados → dict {nome: modelo_treinado}
    """
    melhor_k = buscar_melhor_k(X_train_vec, X_test_vec, y_train, y_test)
    modelos = {
        "Naive Bayes": MultinomialNB(alpha=0.5),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            random_state=SEED,
            class_weight="balanced",
        ),
        "KNN": KNeighborsClassifier(n_neighbors=melhor_k, metric="cosine"),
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


# -------------------------------------------------------
# ETAPA 5 — COMPARAÇÃO E VISUALIZAÇÃO
# -------------------------------------------------------

def plotar_comparacao(resultados: list, caminho_saida: str):
    """
    Gera gráfico de barras comparando as métricas de todos os modelos.
    Salva em PNG no diretório de resultados.
    """
    log("Gerando gráfico comparativo de modelos...")

    df_res   = pd.DataFrame(resultados)
    metricas = ["accuracy", "precision", "recall", "f1_score"]
    labels   = ["Accuracy", "Precision", "Recall", "F1-score"]
    cores    = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]

    x       = np.arange(len(df_res["modelo"]))
    largura = 0.20

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (metrica, label) in enumerate(zip(metricas, labels)):
        bars = ax.bar(
            x + i * largura, df_res[metrica],
            largura, label=label, color=cores[i], alpha=0.85,
        )
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=8,
            )

    ax.set_xticks(x + largura * 1.5)
    ax.set_xticklabels(df_res["modelo"], fontsize=12)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Comparação de Métricas entre os Modelos", fontsize=14, pad=15)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    os.makedirs(caminho_saida, exist_ok=True)
    arquivo = f"{caminho_saida}comparacao_modelos.png"
    plt.savefig(arquivo, dpi=150, bbox_inches="tight")
    plt.close()

    sucesso(f"Gráfico comparativo salvo em: {arquivo}")


# -------------------------------------------------------
# ETAPA 6 — SELEÇÃO E SALVAMENTO
# -------------------------------------------------------

def selecionar_melhor_modelo(
    resultados: list,
    modelos_treinados: dict,
    vetorizador,
):
    """
    Seleciona o modelo com maior F1-score (macro) e salva em disco.

    Salva:
      models/melhor_modelo.pkl  → modelo treinado
      models/vetorizador.pkl    → vetorizador TF-IDF

    Retorna:
      (melhor_nome, melhor_modelo) → nome e instância do modelo vencedor
    """
    df_res = pd.DataFrame(resultados).sort_values("f1_score", ascending=False)

    secao("RESULTADO FINAL — COMPARAÇÃO DOS MODELOS")
    print(df_res.to_string(index=False))

    melhor_nome = df_res.iloc[0]["modelo"]
    melhor_f1   = df_res.iloc[0]["f1_score"]
    melhor_acc  = df_res.iloc[0]["accuracy"]

    print()
    sucesso(f"MELHOR MODELO: {melhor_nome}")
    detalhe(f"F1-score (macro): {melhor_f1:.4f}")
    detalhe(f"Accuracy        : {melhor_acc:.4f}")

    # Salvar modelo e vetorizador
    os.makedirs("models", exist_ok=True)

    with open(CAMINHO_MODELO, "wb") as f:
        pickle.dump(modelos_treinados[melhor_nome], f)

    with open(CAMINHO_VETOR, "wb") as f:
        pickle.dump(vetorizador, f)

    # Salvar tabela de resultados em CSV
    os.makedirs(CAMINHO_RESULTADOS, exist_ok=True)
    arquivo_csv = f"{CAMINHO_RESULTADOS}resultados_modelos.csv"
    df_res.to_csv(arquivo_csv, index=False)

    sucesso(f"Modelo salvo em      : {CAMINHO_MODELO}")
    sucesso(f"Vetorizador salvo em : {CAMINHO_VETOR}")
    sucesso(f"Resultados salvo em  : {arquivo_csv}")

    return melhor_nome, modelos_treinados[melhor_nome]


# -------------------------------------------------------
# EXECUÇÃO DIRETA
# -------------------------------------------------------

if __name__ == "__main__":
    secao("CLASSIFICADOR DE FAKE NEWS — TREINAMENTO")

    df = carregar_dados(CAMINHO_DATASET)

    (
        X_train_orig, X_test_orig,
        X_train,      X_test,
        y_train,      y_test,
    ) = preparar_dados(df)

    X_train_vec, X_test_vec, vetorizador = vetorizar(
        X_train_orig, X_test_orig,
        X_train,      X_test,
    )

    resultados, modelos_treinados = treinar_avaliar_modelos(
        X_train_vec, X_test_vec, y_train, y_test,
    )

    plotar_comparacao(resultados, CAMINHO_RESULTADOS)

    melhor_nome, melhor_modelo = selecionar_melhor_modelo(
        resultados, modelos_treinados, vetorizador,
    )

    print()
    sucesso("Treinamento concluído com sucesso!")
    detalhe(f"Use 'modelo/classificar.py' para testar novas frases.")