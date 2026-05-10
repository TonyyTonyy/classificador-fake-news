"""
=============================================================
UTILS — TERMINAL
=============================================================
Funções utilitárias para saída padronizada no terminal.
Estilo: logs com horário, seções visuais e ícones de status.
=============================================================
"""

from datetime import datetime


# -------------------------------------------------------
# CONSTANTES
# -------------------------------------------------------

LARGURA = 62


# -------------------------------------------------------
# FUNÇÕES DE FORMATAÇÃO
# -------------------------------------------------------

def linha():
    """Imprime uma linha divisória."""
    print("-" * LARGURA)


def linha_dupla():
    """Imprime uma linha divisória dupla (para início/fim)."""
    print("=" * LARGURA)


def log(msg: str):
    """Mensagem de log com horário atual."""
    horario = datetime.now().strftime("%H:%M:%S")
    print(f"[{horario}] {msg}")


def secao(titulo: str):
    """Cabeçalho de seção com linha divisória."""
    print()
    linha()
    print(f"[ {titulo} ]")
    linha()


def secao_dupla(titulo: str):
    """Cabeçalho de seção com linha dupla (mais destaque)."""
    print()
    linha_dupla()
    print(f"  {titulo}")
    linha_dupla()


def sucesso(msg: str):
    """Mensagem de sucesso com ícone verde."""
    print(f"✅ {msg}")


def erro(msg: str):
    """Mensagem de erro com ícone vermelho."""
    print(f"❌ {msg}")


def aviso(msg: str):
    """Mensagem de aviso com ícone amarelo."""
    print(f"⚠️  {msg}")


def info(msg: str):
    """Mensagem informativa com ícone azul."""
    print(f"🔹  {msg}")


def detalhe(msg: str):
    """Mensagem de detalhe indentada (sub-item)."""
    print(f"   → {msg}")


def progresso(atual: int, total: int, descricao: str = ""):
    """Barra de progresso simples no terminal."""
    pct = int((atual / total) * 30) if total > 0 else 0
    barra = "█" * pct + "░" * (30 - pct)
    sufixo = f" {descricao}" if descricao else ""
    print(f"\r   [{barra}] {atual}/{total}{sufixo}", end="", flush=True)
    if atual == total:
        print()