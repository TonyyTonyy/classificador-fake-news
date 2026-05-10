import os
import sys
from utils.terminal import (
    log,
    secao,
    sucesso,
    erro,
    info,
    linha
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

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
        # ETAPA 1 - DATASET

        secao("PREPARAÇÃO DO DATASET")

        log("Importando módulo de preparação...")
        from dados.preparar_dataset import gerar_dataset

        caminho_dataset = "data/dataset_fakenews.csv"

        log("Iniciando coleta e preparação dos dados...")
        df = gerar_dataset(caminho_saida=caminho_dataset)

        sucesso(f"Dataset salvo em: {caminho_dataset}")
        sucesso(f"{len(df)} registros processados")

        # ETAPA 2 - TREINAMENTO

        secao("TREINAMENTO E AVALIAÇÃO")

        log("Importando módulos de treinamento...")

        from modelo.treinar_modelo import (
            carregar_dados,
            preparar_dados,
            vetorizar,
            treinar_avaliar_modelos,
            plotar_comparacao,
            selecionar_melhor_modelo
        )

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
            X_test
        )

        log("Treinando modelos...")
        resultados, modelos_treinados = treinar_avaliar_modelos(
            X_train_vec,
            X_test_vec,
            y_train,
            y_test
        )

        log("Gerando gráficos comparativos...")
        plotar_comparacao(resultados, "results/")

        log("Selecionando melhor modelo...")
        melhor_nome, melhor_modelo = selecionar_melhor_modelo(
            resultados,
            modelos_treinados,
            vetorizador
        )

        sucesso(f"Melhor modelo selecionado: {melhor_nome}")

        # ETAPA 3 - DEMONSTRAÇÃO

        secao("TESTE DE DEMONSTRAÇÃO")

        from modelo.classificar import classificar_frase

        frases_demo = [
            "O TSE confirmou que as urnas eletrônicas passaram por auditoria.",
            "Hackers invadiram as urnas e mudaram os votos durante a apuração.",
            "Lula e Bolsonaro disputaram o segundo turno em outubro de 2022.",
            "Documentos secretos provam que o PT fraudou as eleições com chips chineses.",
            "O voto no Brasil é obrigatório para cidadãos entre 18 e 70 anos."
        ]

        info(f"Executando {len(frases_demo)} testes automáticos...\n")

        for i, frase in enumerate(frases_demo, 1):

            resultado = classificar_frase(
                frase,
                melhor_modelo,
                vetorizador
            )

            pred = resultado["predicao"]
            conf = resultado.get("confianca")

            emoji = "🔴 FAKE" if pred == "Fake" else "🟢 VERDADEIRO"

            conf_str = (
                f" | confiança: {conf:.1f}%"
                if conf else ""
            )

            print(f"[{i}] {frase}")
            print(f"    → {emoji}{conf_str}\n")

        # ETAPA 4 - INTERATIVO

        secao("CLASSIFICADOR INTERATIVO")

        print("Digite uma frase para análise.")
        print("Digite 'sair' para encerrar o sistema.")

        linha()

        while True:

            try:
                frase = input("\n📝 Frase: ").strip()

            except (KeyboardInterrupt, EOFError):
                print("\n")
                log("Encerrando sistema...")
                break

            if not frase:
                erro("Frase vazia.")
                continue

            if frase.lower() in ("sair", "exit", "quit", "q"):
                print()
                log("Encerrando sistema...")
                break

            resultado = classificar_frase(
                frase,
                melhor_modelo,
                vetorizador
            )

            pred = resultado["predicao"]
            conf = resultado.get("confianca")

            emoji = "🔴 FAKE" if pred == "Fake" else "🟢 VERDADEIRO"

            conf_str = (
                f" | confiança: {conf:.1f}%"
                if conf else ""
            )

            print(f"\n→ Resultado: {emoji}{conf_str}")

    except Exception as e:

        print()
        erro("Erro durante execução do sistema")
        print(f"Detalhes: {e}")