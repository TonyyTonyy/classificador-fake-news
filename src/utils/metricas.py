import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
)

from utils.terminal import detalhe, log, sucesso

# CONFIGURAÇÕES

CAMINHO_RESULTADOS = "results/"

def plotar_matriz_confusao(y_test, y_pred, nome_modelo: str, caminho_saida: str):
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
    plt.ylabel("Rótulo Real",     fontsize=12)
    plt.xlabel("Rótulo Previsto", fontsize=12)
    plt.tight_layout()

    nome_arquivo = nome_modelo.lower().replace(" ", "_")
    arquivo = f"{caminho_saida}matriz_{nome_arquivo}.png"
    plt.savefig(arquivo, dpi=150, bbox_inches="tight")
    plt.close()

    detalhe(f"Matriz salva em: {arquivo}")

def plotar_curva_k(historico: list):
    df_k = pd.DataFrame(historico)

    plt.figure(figsize=(10, 5))
    plt.plot(df_k["k"], df_k["f1_score"], marker="o", color="#2196F3", linewidth=2)

    melhor = df_k.loc[df_k["f1_score"].idxmax()]
    plt.axvline(x=melhor["k"], color="#E91E63", linestyle="--",
                label=f"Melhor k={int(melhor['k'])}")
    plt.scatter([melhor["k"]], [melhor["f1_score"]], color="#E91E63", zorder=5)

    plt.title("KNN — F1-score por valor de k", fontsize=14, pad=15)
    plt.xlabel("k (número de vizinhos)", fontsize=12)
    plt.ylabel("F1-score (macro)",        fontsize=12)
    plt.xticks(df_k["k"])
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    os.makedirs(CAMINHO_RESULTADOS, exist_ok=True)
    arquivo = f"{CAMINHO_RESULTADOS}knn_curva_k.png"
    plt.savefig(arquivo, dpi=150, bbox_inches="tight")
    plt.close()

    sucesso(f"Curva de k salva em: {arquivo}")

def plotar_comparacao(resultados: list, caminho_saida: str):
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
    ax.set_ylabel("Score",   fontsize=12)
    ax.set_title("Comparação de Métricas entre os Modelos", fontsize=14, pad=15)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    os.makedirs(caminho_saida, exist_ok=True)
    arquivo = f"{caminho_saida}comparacao_modelos.png"
    plt.savefig(arquivo, dpi=150, bbox_inches="tight")
    plt.close()

    sucesso(f"Gráfico comparativo salvo em: {arquivo}")