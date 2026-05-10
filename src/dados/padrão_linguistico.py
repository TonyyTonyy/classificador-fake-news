"""
Features linguísticas para detecção de fake news eleitorais.
Complementa o TF-IDF com sinais que vetorização pura não captura.
"""

import re
from pathlib import Path
import numpy as np
from scipy.sparse import hstack, csr_matrix

_DIR_PADROES = Path(__file__).parent / "padroes"


def _carregar_padroes(arquivo: str) -> list[re.Pattern]:
    """
    Lê um arquivo de padrões (um por linha) e retorna
    uma lista de expressões regulares compiladas.
    Linhas em branco e comentários (iniciados com #) são ignorados.
    """
    caminho = _DIR_PADROES / arquivo
    padroes = []

    with caminho.open(encoding="utf-8") as f:
        for linha in f:
            linha = linha.strip()
            if not linha or linha.startswith("#"):
                continue
            padroes.append(re.compile(linha, re.IGNORECASE))

    return padroes


# Carregamento feito uma única vez no import do módulo
_PADROES_FAKE   = _carregar_padroes("fake.txt")
_PADROES_TRUE   = _carregar_padroes("true.txt")
_PADROES_ALARME = _carregar_padroes("alarme.txt")

_RE_PONTUACAO_EMOCIONAL = re.compile(r"[!]|\.{2,}")


def _contar_matches(texto: str, padroes: list[re.Pattern]) -> int:
    return sum(1 for p in padroes if p.search(texto))


def extrair_features_linguisticas(textos) -> np.ndarray:
    """
    Retorna matriz (n_amostras × 5) com features não-negativas.

    Colunas:
        0 — ocorrências de padrões de fake news
        1 — ocorrências de padrões institucionais/factuais
        2 — ocorrências de palavras de alarme/urgência
        3 — proporção de letras maiúsculas no texto
        4 — presença de pontuação emocional (! ou ...)
    """
    features = []

    for texto in textos:
        texto = str(texto)
        letras = [c for c in texto if c.isalpha()]

        features.append([
            _contar_matches(texto, _PADROES_FAKE),
            _contar_matches(texto, _PADROES_TRUE),
            _contar_matches(texto, _PADROES_ALARME),
            sum(1 for c in letras if c.isupper()) / max(len(letras), 1),
            int(bool(_RE_PONTUACAO_EMOCIONAL.search(texto))),
        ])

    return np.array(features, dtype=np.float32)


def combinar_features(X_tfidf, textos_originais) -> csr_matrix:
    """
    Concatena a matriz TF-IDF com as features linguísticas.
    Recebe os textos *antes* de qualquer limpeza para preservar
    maiúsculas e pontuação emocional.
    """
    feat_ling = extrair_features_linguisticas(textos_originais)
    return hstack([X_tfidf, csr_matrix(feat_ling)])