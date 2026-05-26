import os
import sys
import pandas as pd
from unidecode import unidecode
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.terminal import log, sucesso, erro, aviso, detalhe, secao

try:
    import spacy
    nlp = spacy.load("pt_core_news_sm", disable=["parser", "ner", "senter"])
except OSError:
    erro("Modelo spaCy 'pt_core_news_sm' não encontrado.")
    detalhe("Execute: python -m spacy download pt_core_news_sm")
    raise

def _processar_doc(doc, remover_stop: bool = True) -> str:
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


def limpar_texto(texto: str, remover_stop: bool = True) -> str:
    if not isinstance(texto, str) or not texto.strip():
        return ""

    doc = nlp(texto.lower())
    return _processar_doc(doc, remover_stop=remover_stop)


def preprocessar_dataframe(
    df: pd.DataFrame,
    coluna_texto: str = "texto",
    remover_stop: bool = True,
) -> pd.DataFrame:
    log("Aplicando limpeza textual...")

    total = len(df)
    df = df.copy()

    textos = [
        str(t).lower() if isinstance(t, str) and str(t).strip() else ""
        for t in df[coluna_texto]
    ]

    resultados = []
    for doc in nlp.pipe(textos, batch_size=200):
        resultados.append(_processar_doc(doc, remover_stop=remover_stop))

    df["texto_limpo"] = resultados

    vazios = (df["texto_limpo"].str.len() == 0).sum()
    df = df[df["texto_limpo"].str.len() > 0].reset_index(drop=True)

    if vazios > 0:
        aviso(f"{vazios} textos removidos (vazios após limpeza)")

    sucesso(f"Pré-processamento concluído: {len(df)}/{total} textos aprovados")
    return df

def criar_vetorizador(
    max_features: int = 5000,
    ngram_range: tuple = (1, 2),
    min_df: int = 1,
) -> TfidfVectorizer:
    vetorizador = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=0.95,
        sublinear_tf=True,
    )

    log(f"Vetorizador TF-IDF criado: max_features={max_features}, ngram={ngram_range}, min_df={min_df}")
    return vetorizador