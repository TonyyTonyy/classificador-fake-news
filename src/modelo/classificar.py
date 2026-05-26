import os
import sys
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dados.preprocessamento import limpar_texto
from dados.padrão_linguistico import combinar_features

MIN_PALAVRAS_LING = 80

def classificar_frase(frase: str, modelo, vetorizador) -> dict:
    if not isinstance(frase, str) or not frase.strip():
        return {"predicao": "Indeterminado", "confianca": None}

    try:
        texto_limpo = limpar_texto(frase)

        if not texto_limpo:
            return {"predicao": "Indeterminado", "confianca": None}

        X_tfidf = vetorizador.transform([texto_limpo])

        n_palavras = len(frase.split())

        if n_palavras >= MIN_PALAVRAS_LING:
            X_vec = combinar_features(X_tfidf, pd.Series([frase]))
        else:
            n_total = (
                modelo.coef_.shape[1]
                if hasattr(modelo, "coef_")
                else X_tfidf.shape[1]
            )
            n_ling = n_total - X_tfidf.shape[1]

            if n_ling > 0:
                pad = sp.csr_matrix(np.zeros((1, n_ling)))
                X_vec = sp.hstack([X_tfidf, pad], format="csr")
            else:
                X_vec = X_tfidf

        pred = modelo.predict(X_vec)[0]

        confianca = None
        if hasattr(modelo, "predict_proba"):
            proba = modelo.predict_proba(X_vec)[0]
            confianca = float(max(proba)) * 100

        resultado = {"predicao": pred, "confianca": confianca}

        return resultado

    except Exception as e:
        return {"predicao": "Erro", "confianca": None, "erro": str(e)}