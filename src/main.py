from utils.metricas import plotar_comparacao
from utils.terminal import (
    log,
    secao,
    sucesso,
    erro,
    info,
    aviso,
    linha,
    exibir_resultado
)
from dados.preparar_dataset import gerar_dataset
from modelo.treinar_modelo import (
    carregar_config,
    hiperparametros,
    carregar_dados,
    preparar_dados,
    vetorizar,
    treinar_avaliar_modelos,
    selecionar_melhor_modelo
)
from modelo.classificar import classificar_frase


def banner():
    print(r"""
[ INICIANDO SISTEMA ]

> Projeto: Classificador de Fake News Eleitorais
> Modelo : Aprendizado Supervisionado
> Base   : Notícias Eleitorais Brasileiras
> Status : ONLINE

--------------------------------------------------------------
""")


if __name__ == "__main__":

    banner()

    try:
        secao("PREPARAÇÃO DO DATASET")

        caminho_dataset = "data/dataset_fakenews.csv"

        log("Iniciando coleta e preparação dos dados...")
        df = gerar_dataset(caminho_saida=caminho_dataset)

        sucesso(f"Dataset salvo em: {caminho_dataset}")
        sucesso(f"{len(df)} registros processados")

        secao("TREINAMENTO E AVALIAÇÃO")

        config = carregar_config()
        params = hiperparametros()

        log("Carregando dataset...")
        df = carregar_dados(caminho_dataset)

        log("Preparando dados...")
        (
            X_train_orig,
            X_test_orig,
            X_train,
            X_test,
            y_train,
            y_test
        ) = preparar_dados(df)

        log("Vetorizando textos...")
        X_train_vec, X_test_vec, vetorizador = vetorizar(
            X_train_orig,
            X_test_orig,
            X_train,
            X_test,
            params_tfidf=params["tfidf"],
        )

        log("Treinando modelos...")
        resultados, modelos_treinados = treinar_avaliar_modelos(
            X_train_vec,
            X_test_vec,
            y_train,
            y_test,
            params=params,
        )

        log("Gerando gráficos comparativos...")
        plotar_comparacao(resultados, "results/")

        log("Selecionando melhor modelo...")
        melhor_nome, melhor_modelo = selecionar_melhor_modelo(
            resultados,
            modelos_treinados,
            vetorizador,
            config,
        )

        secao("TESTE COM AMOSTRAS DO DATASET")

        def _testar_amostras(df_fonte, label_alvo, titulo, n=5):
            df_filtrado = (
                df_fonte[df_fonte["label"] == label_alvo]
                .assign(_tamanho=lambda d: d["texto"].str.len())
                .nsmallest(n, "_tamanho")
                .drop(columns="_tamanho")
                .reset_index(drop=True)
            )

            info(f"{titulo} — {n} menores por nº de caracteres\n")

            for i, row in df_filtrado.iterrows():
                frase      = row["texto"]
                label_real = row["label"]
                preview    = frase[:160] + "..." if len(frase) > 160 else frase
                emoji_real = "🔴 FAKE" if label_real == "Fake" else "🟢 VERDADEIRO"

                resultado = classificar_frase(frase, melhor_modelo, vetorizador)

                print(f"[{i + 1}] Texto ({len(frase)} chars): {preview}")
                print(f"     Real    : {emoji_real}")
                exibir_resultado(resultado, prefixo="     Predito")
                print()

        _testar_amostras(df, "Fake", "Textos FALSOS do dataset")
        _testar_amostras(df, "True", "Textos VERDADEIROS do dataset")

        secao("CLASSIFICADOR INTERATIVO")

        print("Digite um texto para análise (artigo ou trecho longo).")
        print("Digite 'sair' para encerrar o sistema.")

        linha()

        while True:

            try:
                frase = input("\n📝 Texto: ").strip()

            except (KeyboardInterrupt, EOFError):
                print("\n")
                log("Encerrando sistema...")
                break

            if not frase:
                aviso("Entrada vazia — digite algum texto.")
                continue

            if frase.lower() in ("sair", "exit", "quit", "q"):
                print()
                log("Encerrando sistema...")
                break

            try:
                resultado = classificar_frase(frase, melhor_modelo, vetorizador)
            except Exception as e:
                erro(f"Falha ao classificar: {e}")
                aviso("Tente novamente com outro texto.")
                continue

            pred = resultado.get("predicao", "Indeterminado")

            if pred == "Indeterminado":
                aviso("Texto muito curto ou sem conteúdo após limpeza. Tente uma frase maior.")
                continue

            if pred == "Erro":
                erro(f"Erro interno: {resultado.get('erro', 'desconhecido')}")
                aviso("Tente novamente com outro texto.")
                continue

            print()
            exibir_resultado(resultado, prefixo="→ Resultado")
            print()

    except Exception as e:

        print()
        erro("Erro durante execução do sistema")
        print(f"Detalhes: {e}")