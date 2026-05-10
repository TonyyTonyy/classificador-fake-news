"""
=============================================================
CLASSIFICADOR DE NOVAS FRASES
=============================================================
Responsável por:
  1. Carregar modelo treinado
  2. Pré-processar novas frases
  3. Classificar notícias em tempo real
  4. Exibir resultados no padrão visual do sistema
=============================================================
"""

import os
import sys
import pickle
import argparse

# -------------------------------------------------------
# IMPORTS INTERNOS
# -------------------------------------------------------

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dados.preprocessamento import limpar_texto
from dados.padrão_linguistico import combinar_features

from utils.terminal import (
    log,
    secao,
    sucesso,
    erro,
    aviso,
    info,
    detalhe,
    linha
)

# -------------------------------------------------------
# CAMINHOS
# -------------------------------------------------------

CAMINHO_MODELO = "models/melhor_modelo.pkl"
CAMINHO_VETOR  = "models/vetorizador.pkl"


# -------------------------------------------------------
# CARREGAMENTO
# -------------------------------------------------------

def carregar_modelo():
    """
    Carrega modelo treinado e vetorizador salvos.
    """

    log("Verificando arquivos do modelo...")

    if not os.path.exists(CAMINHO_MODELO):
        erro("Modelo treinado não encontrado.")
        detalhe("Execute primeiro o treinamento do sistema.")
        detalhe("Arquivo esperado:")
        print(f"   → {CAMINHO_MODELO}")
        sys.exit(1)

    if not os.path.exists(CAMINHO_VETOR):
        erro("Vetorizador não encontrado.")
        detalhe("Arquivo esperado:")
        print(f"   → {CAMINHO_VETOR}")
        sys.exit(1)

    log("Carregando modelo treinado...")

    with open(CAMINHO_MODELO, "rb") as f:
        modelo = pickle.load(f)

    with open(CAMINHO_VETOR, "rb") as f:
        vetorizador = pickle.load(f)

    nome_modelo = type(modelo).__name__

    sucesso(f"Modelo carregado: {nome_modelo}")

    return modelo, vetorizador


# -------------------------------------------------------
# CLASSIFICAÇÃO
# -------------------------------------------------------

def classificar_frase(frase: str, modelo, vetorizador) -> dict:
    """
    Classifica uma frase utilizando o modelo treinado.
    """

    if not frase or not frase.strip():
        return {"erro": "Frase vazia"}

    texto_limpo = limpar_texto(frase)

    if not texto_limpo:
        return {
            "erro": "Texto inválido após pré-processamento"
        }

    # TF-IDF
    X_tfidf = vetorizador.transform([texto_limpo])

    # Features adicionais
    X_vec = combinar_features(X_tfidf, [frase])

    # Predição
    predicao = modelo.predict(X_vec)[0]

    confianca = None

    if hasattr(modelo, "predict_proba"):
        proba = modelo.predict_proba(X_vec)[0]
        confianca = max(proba) * 100

    return {
        "frase_original": frase,
        "texto_preprocessado": texto_limpo,
        "predicao": predicao,
        "confianca": confianca
    }


# -------------------------------------------------------
# EXIBIÇÃO
# -------------------------------------------------------

def exibir_resultado(resultado: dict):
    """
    Exibe resultado da classificação.
    """

    linha()

    if "erro" in resultado:
        erro(resultado["erro"])
        return

    predicao = resultado["predicao"]
    confianca = resultado.get("confianca")

    if predicao == "Fake":
        emoji = "🔴"
        status = "FAKE NEWS"
    else:
        emoji = "🟢"
        status = "VERDADEIRA"

    print(f"\n{emoji} Resultado: {status}")

    if confianca is not None:
        info(f"Confiança: {confianca:.1f}%")

    print("\n📝 Texto analisado:")
    print(f'   "{resultado["frase_original"]}"')

    print("\n🧹 Texto processado:")
    print(f'   "{resultado["texto_preprocessado"]}"')

    linha()


# -------------------------------------------------------
# MODO INTERATIVO
# -------------------------------------------------------

def modo_interativo(modelo, vetorizador):
    """
    Loop interativo para classificação contínua.
    """

    secao("CLASSIFICADOR INTERATIVO")

    print("Digite uma frase para análise.")
    print("Digite 'sair' para encerrar.")

    linha()

    while True:

        try:
            frase = input("\n📝 Frase: ").strip()

        except (KeyboardInterrupt, EOFError):
            print()
            log("Encerrando classificador...")
            break

        if not frase:
            aviso("Frase vazia.")
            continue

        if frase.lower() in ("sair", "exit", "quit", "q"):
            print()
            log("Encerrando classificador...")
            break

        log("Processando frase...")

        resultado = classificar_frase(
            frase,
            modelo,
            vetorizador
        )

        exibir_resultado(resultado)


# -------------------------------------------------------
# EXECUÇÃO PRINCIPAL
# -------------------------------------------------------

if __name__ == "__main__":

    secao("CLASSIFICADOR DE FAKE NEWS")

    parser = argparse.ArgumentParser(
        description="Classificador de Fake News Eleitorais"
    )

    parser.add_argument(
        "--frase",
        type=str,
        default=None,
        help="Frase para classificação"
    )

    args = parser.parse_args()

    try:

        # Carregar modelo
        modelo, vetorizador = carregar_modelo()

        # Modo linha de comando
        if args.frase:

            secao("CLASSIFICAÇÃO VIA ARGUMENTO")

            resultado = classificar_frase(
                args.frase,
                modelo,
                vetorizador
            )

            exibir_resultado(resultado)

        # Modo interativo
        else:
            modo_interativo(modelo, vetorizador)

    except Exception as e:

        print()

        erro("Erro durante execução do classificador")

        detalhe(str(e))