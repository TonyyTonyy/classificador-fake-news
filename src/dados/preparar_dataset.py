"""
=============================================================
DADOS — PREPARAÇÃO DO DATASET
=============================================================
Responsável por:
  1. Coleta de fake news via FactCheckExplorer (Google)
  2. Coleta de notícias verdadeiras via feeds RSS
  3. Mapeamento de ratings para labels (Fake / True)
  4. Filtragem por contexto eleitoral
  5. Balanceamento e exportação do dataset final
=============================================================
"""

import os
import sys
import re
import time
import requests
import numpy as np
import pandas as pd
import feedparser

from pathlib import Path
from factcheckexplorer.factcheckexplorer import FactCheckLib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.terminal import (
    log, secao, sucesso, erro, aviso, info, detalhe, linha, progresso
)

np.random.seed(42)


# -------------------------------------------------------
# CONFIGURAÇÃO DE CAMINHOS
# -------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR    = SCRIPT_DIR.parent
ROOT_DIR   = SRC_DIR.parent
DATA_DIR   = ROOT_DIR / "data"
RAW_DIR    = DATA_DIR / "raw"

os.chdir(ROOT_DIR)


# -------------------------------------------------------
# KEYWORDS E RATINGS
# -------------------------------------------------------

KEYWORDS_FAKE = [
    "apuração", "Bolsonaro", "Presidente", "STF",
    "fraude urna", "fraude TSE",
]

KEYWORDS_TRUE = [
    "eleição", "Lula", "STF", "TSE",
    "votação", "urna eletrônica", "democracia",
]

RATINGS_FAKE = [
    "false", "falso", "fake", "incorrect", "incorreto",
    "enganoso", "misleading", "distorted", "distorcido",
    "not true", "não é verdade", "mostly false", "pants on fire",
]

RATINGS_TRUE = [
    "true", "verdadeiro", "correct", "correto", "accurate",
    "mostly true", "confirmed", "confirmado",
]

# -------------------------------------------------------
# FEEDS RSS
# -------------------------------------------------------

FEEDS_AGENCIA_BRASIL = [
    "http://agenciabrasil.ebc.com.br/rss/politica/feed.xml",
    "http://agenciabrasil.ebc.com.br/rss/ultimasnoticias/feed.xml",
    "http://agenciabrasil.ebc.com.br/rss/direitos-humanos/feed.xml",
    "http://agenciabrasil.ebc.com.br/rss/economia/feed.xml",
    "http://agenciabrasil.ebc.com.br/rss/geral/feed.xml",
    "http://agenciabrasil.ebc.com.br/rss/justica/feed.xml",
]

FEEDS_EXTRAS = [
    "https://g1.globo.com/dynamo/politica/rss2.xml",
    "https://www12.senado.leg.br/noticias/rss",
    "https://www.camara.leg.br/noticias/rss",
    "https://www.poder360.com.br/feed/",
    "https://www.gov.br/pt-br/noticias/rss",
]


# -------------------------------------------------------
# FILTRO ELEITORAL
# -------------------------------------------------------

FILTRO_ELEITORAL = [
    "eleição", "eleições", "eleitoral", "candidato", "candidatura",
    "urna", "TSE", "voto", "votação", "campanha", "partido",
    "Lula", "Bolsonaro", "presidente", "governador", "senador",
    "deputado", "prefeito", "vereador", "segundo turno", "primeiro turno",
    "congresso", "senado", "câmara", "governo federal", "ministério",
    "STF", "STJ", "PGR", "política", "reforma", "orçamento",
    "democracia", "constituição", "legislação", "parlamentar",
]


# -------------------------------------------------------
# FUNÇÕES AUXILIARES
# -------------------------------------------------------

def mapear_label(rating: str):
    """Mapeia o rating de fact-check para 'Fake' ou 'True'."""
    rating_lower = str(rating).lower().strip()

    if any(r in rating_lower for r in RATINGS_FAKE):
        return "Fake"
    if any(r in rating_lower for r in RATINGS_TRUE):
        return "True"

    return None


def mover_csv_sobrescrevendo(origem: Path, destino: Path):
    """Move um CSV, sobrescrevendo o destino se existir."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    if destino.exists():
        destino.unlink()
    origem.replace(destino)


def texto_relevante(texto: str, usar_filtro: bool = True) -> bool:
    """Verifica se o texto contém ao menos um termo eleitoral."""
    if not usar_filtro or not FILTRO_ELEITORAL:
        return True
    texto_lower = texto.lower()
    return any(termo.lower() in texto_lower for termo in FILTRO_ELEITORAL)


# -------------------------------------------------------
# COLETA — FAKE NEWS (FactCheckExplorer)
# -------------------------------------------------------

def coletar_dados_fake(keywords: list = KEYWORDS_FAKE) -> pd.DataFrame:
    """
    Coleta afirmações checadas via FactCheckExplorer (Google).
    Itera sobre cada keyword e consolida os resultados.
    """
    secao("COLETA DE DADOS FAKE — FactCheckExplorer")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    registros = []
    total_keywords = len(keywords)

    for i, keyword in enumerate(keywords, 1):
        log(f"[{i}/{total_keywords}] Buscando: '{keyword}'...")

        try:
            fact_check = FactCheckLib(query=keyword, language="pt", num_results=200)
            fact_check.process()

            slug = keyword.replace(" ", "_")
            possiveis = [
                ROOT_DIR / f"{slug}_factcheck.csv",
                ROOT_DIR / f"{slug}.csv",
                ROOT_DIR / f"{keyword.lower()}_factcheck.csv",
            ]
            csv_encontrado = next((p for p in possiveis if p.exists()), None)

            if not csv_encontrado:
                csvs = (
                    list(ROOT_DIR.glob("*factcheck*.csv"))
                    + list(ROOT_DIR.glob(f"*{slug}*.csv"))
                )
                if csvs:
                    csv_encontrado = csvs[0]

            if csv_encontrado:
                df_temp = pd.read_csv(csv_encontrado)
                df_temp["keyword_busca"] = keyword
                registros.append(df_temp)
                sucesso(f"{len(df_temp)} registros coletados para '{keyword}'")
                destino = RAW_DIR / csv_encontrado.name
                mover_csv_sobrescrevendo(csv_encontrado, destino)
            else:
                aviso(f"Nenhum CSV gerado para '{keyword}'")

        except Exception as e:
            erro(f"Falha ao buscar '{keyword}': {e}")

        time.sleep(2)

    if not registros:
        raise RuntimeError("Nenhum dado Fake coletado. Verifique conexão com a API.")

    df = pd.concat(registros, ignore_index=True)
    sucesso(f"Total bruto coletado: {len(df)} registros")
    return df


def processar_fake(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Processa o DataFrame bruto do FactCheckExplorer:
      - Renomeia colunas
      - Remove duplicatas
      - Mapeia ratings para labels
      - Filtra apenas registros classificados como 'Fake'
    """
    log("Processando dados Fake...")

    df = df_raw.rename(columns={"Claim": "texto", "Verdict": "rating_original"})
    df = df.drop_duplicates(subset=["texto"])
    df = df.dropna(subset=["texto", "rating_original"])

    df["label"] = df["rating_original"].apply(mapear_label)

    removidos = df["label"].isna().sum()
    df = df.dropna(subset=["label"])

    if removidos > 0:
        aviso(f"{removidos} registros removidos (rating ambíguo)")

    df_fake = df[df["label"] == "Fake"].copy()
    colunas = [c for c in ["texto", "label", "rating_original", "keyword_busca"]
               if c in df_fake.columns]

    sucesso(f"Fake news processadas: {len(df_fake)} registros válidos")
    return df_fake[colunas]


# -------------------------------------------------------
# COLETA — NOTÍCIAS VERDADEIRAS (RSS)
# -------------------------------------------------------

def _coletar_rss(
    feeds: list,
    fonte_nome: str,
    max_por_feed: int = 200,
    usar_filtro: bool = True,
) -> list:
    """
    Coleta entradas de uma lista de feeds RSS.
    Aplica filtro eleitoral quando usar_filtro=True.
    """
    registros = []
    total_feeds = len(feeds)

    for i, feed_url in enumerate(feeds, 1):
        nome_feed = feed_url.split("/")[-2] if feed_url.count("/") >= 2 else feed_url
        log(f"[{i}/{total_feeds}] [{fonte_nome}] Feed: '{nome_feed}'")

        try:
            resp = requests.get(
                feed_url,
                timeout=15,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            resp.raise_for_status()

            raw_text = resp.content.decode("utf-8", errors="replace")
            raw_text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", raw_text)
            feed = feedparser.parse(raw_text)

            aprovadas = 0
            for entry in feed.entries[:max_por_feed]:
                titulo = entry.get("title", "").strip()
                resumo = entry.get("summary", "").strip()
                texto  = f"{titulo}. {resumo}" if resumo else titulo
                texto  = re.sub(r"<[^>]+>", " ", texto)
                texto  = re.sub(r"\s+", " ", texto).strip()

                if not texto or len(texto) < 30:
                    continue
                if not texto_relevante(texto, usar_filtro=usar_filtro):
                    continue

                registros.append({
                    "texto":           texto,
                    "label":           "True",
                    "rating_original": f"{fonte_nome}_{nome_feed}",
                    "keyword_busca":   f"rss_{nome_feed}",
                })
                aprovadas += 1

            info(f"{aprovadas} entradas aprovadas")

        except Exception as e:
            erro(f"Falha no feed '{nome_feed}': {e}")

        time.sleep(1)

    return registros

""" def coletar_dados_true(keywords: list = KEYWORDS_TRUE) -> pd.DataFrame:
    secao("COLETA DE DADOS TRUE — FactCheckExplorer")

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    registros = []
    total_keywords = len(keywords)

    for i, keyword in enumerate(keywords, 1):
        log(f"[{i}/{total_keywords}] Buscando: '{keyword}'...")

        try:
            fact_check = FactCheckLib(query=keyword, language="pt", num_results=200)
            fact_check.process()

            slug = keyword.replace(" ", "_")
            possiveis = [
                ROOT_DIR / f"{slug}_factcheck.csv",
                ROOT_DIR / f"{slug}.csv",
                ROOT_DIR / f"{keyword.lower()}_factcheck.csv",
            ]
            csv_encontrado = next((p for p in possiveis if p.exists()), None)

            if not csv_encontrado:
                csvs = (
                    list(ROOT_DIR.glob("*factcheck*.csv"))
                    + list(ROOT_DIR.glob(f"*{slug}*.csv"))
                )
                if csvs:
                    csv_encontrado = csvs[0]

            if csv_encontrado:
                df_temp = pd.read_csv(csv_encontrado)
                df_temp["keyword_busca"] = keyword
                registros.append(df_temp)
                sucesso(f"{len(df_temp)} registros coletados para '{keyword}'")
                destino = RAW_DIR / csv_encontrado.name
                mover_csv_sobrescrevendo(csv_encontrado, destino)
            else:
                aviso(f"Nenhum CSV gerado para '{keyword}'")

        except Exception as e:
            erro(f"Falha ao buscar '{keyword}': {e}")

        time.sleep(2)

    if not registros:
        raise RuntimeError("Nenhum dado True coletado. Verifique conexão com a API.")

    df_raw = pd.concat(registros, ignore_index=True)

    # Reutiliza o mesmo fluxo de mapeamento, filtrando só 'True'
    df = df_raw.rename(columns={"Claim": "texto", "Verdict": "rating_original"})
    df = df.drop_duplicates(subset=["texto"])
    df = df.dropna(subset=["texto", "rating_original"])
    df["label"] = df["rating_original"].apply(mapear_label)
    df = df.dropna(subset=["label"])

    df_true = df[df["label"] == "True"].copy()
    colunas = [c for c in ["texto", "label", "rating_original", "keyword_busca"]
               if c in df_true.columns]

    sucesso(f"True claims processadas: {len(df_true)} registros válidos")
    return df_true[colunas] """

def coletar_rss_true() -> pd.DataFrame:
    secao("COLETA TRUE — RSS (EBC + fontes extras)")

    registros = []

    log("Iniciando coleta — Agência Brasil (EBC)...")
    registros += _coletar_rss(
        FEEDS_AGENCIA_BRASIL,
        fonte_nome="agencia_brasil",
        max_por_feed=200,
        usar_filtro=True,
    )

    log("Iniciando coleta — Fontes extras...")
    registros += _coletar_rss(
        FEEDS_EXTRAS,
        fonte_nome="extra",
        max_por_feed=200,
        usar_filtro=False,
    )

    if not registros:
        raise RuntimeError("Nenhuma entrada True coletada via RSS.")

    df = pd.DataFrame(registros).drop_duplicates(subset=["texto"])

    # Salvar dados True brutos
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    caminho_true_raw = RAW_DIR / "dataset_truenews.csv"
    df.to_csv(caminho_true_raw, index=False, encoding="utf-8")

    sucesso(f"Total True coletado (sem duplicatas): {len(df)} registros")
    detalhe(f"Salvo em: {caminho_true_raw}")

    return df


# -------------------------------------------------------
# BALANCEAMENTO
# -------------------------------------------------------

def balancear(
    df_fake: pd.DataFrame,
    df_true: pd.DataFrame,
    max_ratio: int = 1,
) -> pd.DataFrame:
    """
    Balanceia as classes Fake e True.

    Parâmetros:
      max_ratio - proporção máxima True:Fake (ex: 1 = equilibrado)

    Se o número de amostras Fake ultrapassar o limite,
    realiza downsampling aleatório na classe Fake.
    """
    n_true = len(df_true)
    n_fake = len(df_fake)
    limite = n_true * max_ratio

    log(f"Balanceamento — Fake: {n_fake} | True: {n_true}")

    if n_fake > limite:
        df_fake = df_fake.sample(n=limite, random_state=42)
        aviso(f"Fake reduzido para {limite} (proporção {max_ratio}:1)")
    else:
        proporcao = n_fake / n_true if n_true > 0 else float("inf")
        sucesso(f"Proporção {proporcao:.1f}:1 — dentro do limite ({max_ratio}:1)")

    df_final = pd.concat([df_fake, df_true], ignore_index=True)
    df_final = df_final.sample(frac=1, random_state=42).reset_index(drop=True)

    return df_final


# -------------------------------------------------------
# FUNÇÃO PRINCIPAL
# -------------------------------------------------------

def gerar_dataset(caminho_saida: str = None) -> pd.DataFrame:
    """
    Orquestra todo o pipeline de preparação do dataset:
      1. Coleta dados Fake via FactCheckExplorer
      2. Processa e filtra os dados Fake
      3. Coleta dados True via RSS
      4. Balanceia as classes
      5. Salva o dataset final em CSV

    Parâmetros:
      caminho_saida - caminho do CSV de saída (padrão: data/dataset_fakenews.csv)

    Retorna:
      DataFrame final com colunas: texto, label, rating_original, keyword_busca
    """
    if caminho_saida is None:
        caminho_saida = str(DATA_DIR / "dataset_fakenews.csv")

    # Etapa 1 — Fake
    df_raw  = coletar_dados_fake()
    df_fake = processar_fake(df_raw)

    # Etapa 2 — True
    df_true = coletar_rss_true()
    df_true = df_true.drop_duplicates(subset=["texto"]).reset_index(drop=True)

    if len(df_fake) == 0:
        raise RuntimeError("Nenhum dado Fake disponível após processamento.")
    if len(df_true) == 0:
        raise RuntimeError("Nenhum dado True coletado de nenhuma fonte.")

    # Etapa 3 — Balancear
    df_final = balancear(df_fake, df_true, max_ratio=1)

    # Etapa 4 — Salvar
    Path(caminho_saida).parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(caminho_saida, index=False, encoding="utf-8")

    # Resumo final
    linha()
    sucesso(f"Dataset final gerado: {len(df_final)} registros")
    detalhe(f"True  : {sum(df_final['label'] == 'True')}")
    detalhe(f"Fake  : {sum(df_final['label'] == 'Fake')}")
    detalhe(f"Salvo em: {caminho_saida}")
    linha()

    return df_final


# -------------------------------------------------------
# EXECUÇÃO DIRETA
# -------------------------------------------------------

if __name__ == "__main__":
    secao("PREPARAÇÃO DO DATASET — EXECUÇÃO DIRETA")

    df = gerar_dataset()

    print("\nDistribuição:")
    print(df["label"].value_counts().to_string())

    print("\nExemplos:")
    print(df[["texto", "label", "rating_original"]].head(10).to_string(index=False))