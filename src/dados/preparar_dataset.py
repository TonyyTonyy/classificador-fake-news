import io
import os
import sys
import json
import zipfile
import requests
import numpy as np
import pandas as pd

from pathlib import Path

from utils.terminal import (
    log, secao, sucesso, erro, aviso, info, detalhe, linha, limpar_texto
)

np.random.seed(42)

# CONFIGURAÇÃO DE CAMINHOS

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR    = SCRIPT_DIR.parent
ROOT_DIR   = SRC_DIR.parent
DATA_DIR   = ROOT_DIR / "data"
RAW_DIR    = DATA_DIR / "raw"

os.chdir(ROOT_DIR)

# CONFIGURAÇÕES GERAIS

URL_CORPUS    = "https://github.com/roneysco/Fake.br-Corpus/archive/refs/heads/master.zip"
SUBDIR_TEXTOS = "Fake.br-Corpus-master/full_texts"

LABEL_FAKE = "Fake"
LABEL_TRUE = "True"
MAX_RATIO  = 1

MIN_PALAVRAS = 80
MAX_PALAVRAS = 600

CAMINHO_CONFIG = DATA_DIR / "dataset_config.json"

# DOWNLOAD E EXTRAÇÃO

def baixar_e_extrair(destino: Path) -> Path:
    secao("DOWNLOAD — Fake.Br Corpus (GitHub)")

    pasta_full_texts = destino / "Fake.br-Corpus-master" / "full_texts"

    if pasta_full_texts.exists() and any(pasta_full_texts.rglob("*.txt")):
        aviso("Corpus já extraído localmente — pulando download.")
        detalhe(f"Caminho: {pasta_full_texts}")
        return pasta_full_texts

    destino.mkdir(parents=True, exist_ok=True)

    log(f"Baixando corpus de:\n  {URL_CORPUS}")
    log("Aguarde — o arquivo tem ~8 MB...")

    try:
        resp = requests.get(URL_CORPUS, timeout=60, stream=True)
        resp.raise_for_status()

        conteudo = b""
        baixados = 0
        for chunk in resp.iter_content(chunk_size=1024 * 64):
            conteudo += chunk
            baixados += len(chunk)

        sucesso(f"Download concluído ({baixados / 1024 / 1024:.1f} MB)")

    except requests.RequestException as e:
        raise RuntimeError(
            f"Falha no download do corpus: {e}\n"
            "Verifique sua conexão com a internet."
        )

    log("Extraindo ZIP...")
    with zipfile.ZipFile(io.BytesIO(conteudo)) as zf:
        zf.extractall(destino)

    if not pasta_full_texts.exists():
        raise RuntimeError(
            f"Extração concluída, mas pasta esperada não encontrada:\n"
            f"  {pasta_full_texts}\n"
            f"Conteúdo extraído em: {destino}"
        )

    sucesso(f"Extração concluída: {pasta_full_texts}")
    return pasta_full_texts

# LEITURA DOS ARQUIVOS

def ler_arquivos(pasta_full_texts: Path) -> pd.DataFrame:
    secao("LEITURA DOS ARQUIVOS")

    mapeamento = {
        "fake": LABEL_FAKE,
        "true": LABEL_TRUE,
    }

    registros = []

    for pasta_nome, label in mapeamento.items():
        pasta = pasta_full_texts / pasta_nome

        if not pasta.exists():
            aviso(f"Pasta não encontrada: {pasta}")
            continue

        arquivos = [f for f in pasta.iterdir() if f.suffix == ".txt"]
        info(f"Pasta '{pasta_nome}': {len(arquivos)} arquivos")

        for arquivo in arquivos:
            try:
                texto = arquivo.read_text(encoding="utf-8", errors="replace")
            except Exception as e:
                aviso(f"Erro ao ler '{arquivo.name}': {e}")
                continue

            texto = limpar_texto(texto)

            if len(texto.strip()) < 10:
                continue

            registros.append({
                "texto":          texto,
                "label":          label,
                "arquivo_origem": arquivo.name,
            })

    if not registros:
        raise RuntimeError(
            f"Nenhum arquivo lido de '{pasta_full_texts}'.\n"
            "Verifique se o ZIP foi extraído corretamente."
        )

    df = pd.DataFrame(registros)
    df = df.drop_duplicates(subset=["texto"]).reset_index(drop=True)

    sucesso(f"Artigos lidos: {len(df)}")
    info(f"  Fake : {(df['label'] == LABEL_FAKE).sum()}")
    info(f"  True : {(df['label'] == LABEL_TRUE).sum()}")

    return df

def filtrar_janela_palavras(df: pd.DataFrame) -> pd.DataFrame:
    secao("FILTRO — JANELA DE PALAVRAS")

    total = len(df)
    df = df.copy()
    df["n_palavras"] = df["texto"].str.split().str.len()

    curtos = (df["n_palavras"] < MIN_PALAVRAS).sum()
    df = df[df["n_palavras"] >= MIN_PALAVRAS].reset_index(drop=True)
    if curtos > 0:
        aviso(f"{curtos} artigos descartados por serem muito curtos (< {MIN_PALAVRAS} palavras)")

    longos = (df["n_palavras"] > MAX_PALAVRAS).sum()
    df = df[df["n_palavras"] <= MAX_PALAVRAS].reset_index(drop=True)
    if longos > 0:
        aviso(f"{longos} artigos descartados por serem muito longos (> {MAX_PALAVRAS} palavras)")

    sucesso(f"Artigos aprovados: {len(df)}/{total}")
    detalhe(f"  Média de palavras por artigo: {df['n_palavras'].mean():.0f}")
    detalhe(f"  Mínimo: {df['n_palavras'].min()} | Máximo: {df['n_palavras'].max()}")

    return df.drop(columns=["n_palavras"])

def balancear(df: pd.DataFrame, max_ratio: int = MAX_RATIO) -> pd.DataFrame:
    secao("BALANCEAMENTO")

    df_fake = df[df["label"] == LABEL_FAKE]
    df_true = df[df["label"] == LABEL_TRUE]

    n_fake = len(df_fake)
    n_true = len(df_true)

    log(f"Antes — Fake: {n_fake} | True: {n_true}")

    n_menor = min(n_fake, n_true)
    limite  = n_menor * max_ratio

    if n_fake > limite:
        df_fake = df_fake.sample(n=limite, random_state=42)
        aviso(f"Fake reduzido para {limite}")

    if n_true > limite:
        df_true = df_true.sample(n=limite, random_state=42)
        aviso(f"True reduzido para {limite}")

    df_bal = pd.concat([df_fake, df_true], ignore_index=True)
    df_bal = df_bal.sample(frac=1, random_state=42).reset_index(drop=True)

    sucesso(
        f"Depois — Fake: {(df_bal['label'] == LABEL_FAKE).sum()} | "
        f"True : {(df_bal['label'] == LABEL_TRUE).sum()}"
    )

    return df_bal

def salvar_config(n_registros: int):
    config = {
        "n_registros":               n_registros,
        "min_palavras":              MIN_PALAVRAS,
        "max_palavras":              MAX_PALAVRAS,
        "aviso_texto_curto_abaixo_de": MIN_PALAVRAS,
    }

    CAMINHO_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    with open(CAMINHO_CONFIG, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    detalhe(f"Configuração salva em: {CAMINHO_CONFIG}")

def gerar_dataset(caminho_saida: str = None) -> pd.DataFrame:
    if caminho_saida is None:
        caminho_saida = str(DATA_DIR / "dataset_fakenews.csv")

    pasta_textos = baixar_e_extrair(RAW_DIR)
    df = ler_arquivos(pasta_textos)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    caminho_raw = RAW_DIR / "fakebr_raw.csv"
    df.to_csv(caminho_raw, index=False, encoding="utf-8")
    detalhe(f"Bruto salvo em: {caminho_raw}")

    df_filtrado = filtrar_janela_palavras(df)
    df_final = balancear(df_filtrado, max_ratio=MAX_RATIO)

    Path(caminho_saida).parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(caminho_saida, index=False, encoding="utf-8")

    salvar_config(len(df_final))

    linha()
    sucesso(f"Dataset final gerado: {len(df_final)} registros")
    detalhe(f"  Fake : {(df_final['label'] == LABEL_FAKE).sum()}")
    detalhe(f"  True : {(df_final['label'] == LABEL_TRUE).sum()}")
    detalhe(f"  Janela: {MIN_PALAVRAS}–{MAX_PALAVRAS} palavras")
    detalhe(f"  Salvo em: {caminho_saida}")
    linha()

    return df_final

if __name__ == "__main__":
    secao("PREPARAÇÃO DO DATASET — EXECUÇÃO DIRETA")

    df = gerar_dataset()

    print("\nDistribuição:")
    print(df["label"].value_counts().to_string())

    print("\nExemplos de textos gerados:")
    for i, row in df.head(5).iterrows():
        n_palavras = len(str(row["texto"]).split())
        print(f"  [{row['label']:4}] ({n_palavras:3} palavras) {str(row['texto'])[:90]}...")