"""
=============================================================
DADOS — PRÉ-PROCESSAMENTO
=============================================================
Responsável por:
  1. Limpeza e normalização de textos com spaCy
  2. Lematização e remoção de stopwords
  3. Pré-processamento do DataFrame completo
  4. Criação do vetorizador TF-IDF
=============================================================
"""

import os
import sys
import pandas as pd
from unidecode import unidecode
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.terminal import log, sucesso, erro, aviso, detalhe, secao

# -------------------------------------------------------
# CARREGAMENTO DO MODELO SPACY
# -------------------------------------------------------

try:
    import spacy
    nlp = spacy.load("pt_core_news_sm")
except OSError:
    erro("Modelo spaCy 'pt_core_news_sm' não encontrado.")
    detalhe("Execute: python -m spacy download pt_core_news_sm")
    raise


# -------------------------------------------------------
# FUNÇÕES DE LIMPEZA
# -------------------------------------------------------

def limpar_texto(texto: str, remover_stop: bool = True) -> str:
    """
    Limpa e normaliza um texto usando spaCy.

    Etapas:
      - Conversão para minúsculas
      - Remoção de pontuação, espaços, URLs e números
      - Remoção de stopwords (opcional)
      - Remoção de tokens com ≤ 2 caracteres
      - Lematização + remoção de acentos
    """
    if not isinstance(texto, str) or not texto.strip():
        return ""

    doc = nlp(texto.lower())

    tokens = []
    for token in doc:
        if token.is_punct or token.is_space:
            continue
        if token.like_url or token.like_num:
            continue
        if remover_stop and token.is_stop:
            continue
        if len(token.text) <= 2:
            continue

        forma = unidecode(token.lemma_)
        tokens.append(forma)

    return " ".join(tokens)


def preprocessar_dataframe(
    df: pd.DataFrame,
    coluna_texto: str = "texto",
    remover_stop: bool = True,
) -> pd.DataFrame:
    """
    Aplica limpeza de texto em todo o DataFrame.

    Parâmetros:
      df           - DataFrame com coluna de texto
      coluna_texto - nome da coluna com o texto bruto
      remover_stop - se True, remove stopwords durante a limpeza

    Retorna:
      DataFrame com coluna 'texto_limpo' adicionada,
      sem linhas com texto vazio após o processamento.
    """
    log("Aplicando limpeza textual...")

    total = len(df)
    df = df.copy()

    df["texto_limpo"] = df[coluna_texto].apply(
        lambda t: limpar_texto(t, remover_stop=remover_stop)
    )

    # Remover linhas com texto vazio após limpeza
    vazios = (df["texto_limpo"].str.len() == 0).sum()
    df = df[df["texto_limpo"].str.len() > 0].reset_index(drop=True)

    if vazios > 0:
        aviso(f"{vazios} textos removidos (vazios após limpeza)")

    sucesso(f"Pré-processamento concluído: {len(df)}/{total} textos aprovados")
    return df


# -------------------------------------------------------
# VETORIZADOR TF-IDF
# -------------------------------------------------------

def criar_vetorizador(
    max_features: int = 5000,
    ngram_range: tuple = (1, 2),
) -> TfidfVectorizer:
    """
    Cria e retorna um vetorizador TF-IDF configurado.

    Parâmetros:
      max_features - número máximo de features (vocabulário)
      ngram_range  - intervalo de n-gramas (ex: (1,2) = unigramas + bigramas)

    Configurações:
      min_df=1       → inclui termos que aparecem ao menos 1 vez
      max_df=0.95    → ignora termos em mais de 95% dos documentos
      sublinear_tf   → aplica log(tf) para suavizar frequências altas
    """
    vetorizador = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=1,
        max_df=0.95,
        sublinear_tf=True,
    )

    log(f"Vetorizador TF-IDF criado: max_features={max_features}, ngram={ngram_range}")
    return vetorizador


# -------------------------------------------------------
# EXECUÇÃO DIRETA (TESTE)
# -------------------------------------------------------

if __name__ == "__main__":
    secao("TESTE — PRÉ-PROCESSAMENTO")

    textos_teste = [
        "As urnas eletrônicas foram hackeadas! O resultado foi completamente fraudado!!!",
        "O TSE confirmou que as eleições de 2022 foram devidamente auditadas com sucesso.",
        "Lula ganhou com forte apoio do Partido dos Trabalhadores em todo o Brasil.",
        "https://fake-news.com/urna-hackeada-2022",
        "123 votos a mais foram computados ilegalmente no segundo turno.",
    ]

    log(f"Testando {len(textos_teste)} frases...\n")

    for i, t in enumerate(textos_teste, 1):
        limpo = limpar_texto(t)
        print(f"[{i}] Original : {t}")
        print(f"    Limpo    : {limpo}\n")

    sucesso("Módulo de pré-processamento funcionando corretamente.")