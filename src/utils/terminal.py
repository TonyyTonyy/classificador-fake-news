from datetime import datetime
import re

# CONSTANTE

LARGURA = 62

# FUNÇÕES DE FORMATAÇÃO

def linha():
    print("-" * LARGURA)


def linha_dupla():
    print("=" * LARGURA)


def log(msg: str):
    horario = datetime.now().strftime("%H:%M:%S")
    print(f"[{horario}] {msg}")


def secao(titulo: str):
    print()
    linha()
    print(f"[ {titulo} ]")
    linha()


def secao_dupla(titulo: str):
    print()
    linha_dupla()
    print(f"  {titulo}")
    linha_dupla()


def sucesso(msg: str):
    print(f"✅ {msg}")


def erro(msg: str):
    print(f"❌ {msg}")


def aviso(msg: str):
    print(f"⚠️  {msg}")


def info(msg: str):
    print(f"🔹  {msg}")


def detalhe(msg: str):
    print(f"   → {msg}")


def progresso(atual: int, total: int, descricao: str = ""):
    pct = int((atual / total) * 30) if total > 0 else 0
    barra = "█" * pct + "░" * (30 - pct)
    sufixo = f" {descricao}" if descricao else ""
    print(f"\r   [{barra}] {atual}/{total}{sufixo}", end="", flush=True)
    if atual == total:
        print()

def limpar_texto(texto: str) -> str:
    texto = re.sub(r"<[^>]+>", " ", texto)
    texto = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", texto)
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip()

def exibir_resultado(resultado: dict, prefixo: str = "→ Resultado"):
    pred  = resultado.get("predicao", "Indeterminado")
    conf  = resultado.get("confianca")
    warn  = resultado.get("aviso")
    err   = resultado.get("erro")

    if pred == "Fake":
        emoji = "🔴 FAKE"
    elif pred == "True":
        emoji = "🟢 VERDADEIRO"
    else:
        emoji = f"⚠️  {pred.upper()}"

    conf_str = f" | confiança: {conf:.1f}%" if conf is not None else ""
    print(f"{prefixo}: {emoji}{conf_str}")

    if warn:
        print(f"    ⚠️  {warn}")
    if err:
        print(f"    ❌ Erro interno: {err}")