"""
=============================================================
AV3 -- Inteligência Artificial -- UNIFOR
Parte 2.1: Problema das 8 Rainhas com Simulated Annealing
=============================================================
Representação : x = [x0, ..., x7], xi _ {0,...,7} = linha da rainha
                na coluna i.
Função objetivo: f(x) = 28 - h(x)  ->  MAXIMIZAR
                 h(x) = número de pares de rainhas em conflito
                 Ótimo = f(x) = 28  (zero ataques)
=============================================================
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


import numpy as np
import random
import time
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict


# ============================================================
# 1. FUNÇÃO OBJETIVO
# ============================================================

def contar_ataques(x):
    """
    Conta pares de rainhas em conflito.
    Dois ataques possíveis:
      - mesma linha : x[i] == x[j]
      - diagonal    : |x[i] - x[j]| == |i - j|
    (Uma rainha por coluna por construção -> ataques em coluna impossíveis)
    """
    n = len(x)
    ataques = 0
    for i in range(n):
        for j in range(i + 1, n):
            if x[i] == x[j] or abs(x[i] - x[j]) == abs(i - j):
                ataques += 1
    return ataques


def f_rainhas(x):
    """f(x) = 28 - h(x). Maximizar -> ótimo = 28."""
    return 28 - contar_ataques(x)


# ============================================================
# 2. PERTURBAÇÃO
# ============================================================

def perturbar(x):
    """
    Perturbação LOCAL: altera a linha de UMA rainha aleatória para
    qualquer linha diferente da atual. Mantém uma rainha por coluna.
    """
    nova = x.copy()
    col = random.randint(0, 7)
    linhas_possiveis = [r for r in range(8) if r != nova[col]]
    nova[col] = random.choice(linhas_possiveis)
    return nova


# ============================================================
# 3. SIMULATED ANNEALING
# ============================================================

def simulated_annealing(T0=100.0, alpha=0.995, max_iter=10_000,
                        seed=None):
    """
    Simulated Annealing para o problema das 8 Rainhas.

    Decisões de projeto:
    ---------------------------------------------------------
    • T0 = 100: temperatura inicial alta o suficiente para aceitar
      qualquer piora (e^(Delta/T0) ~= e^(-1/100) ~= 0.99 para Delta=-1).
      Isso garante exploração ampla no início.

    • Resfriamento geométrico: T_k = T0 · alpha^k  com alpha = 0.995.
      Ao fim de 10 000 iterações: T ~= 100 · 0.995^10000 ~= 1.9e-22
      (temperatura efetivamente zero -> busca gulosa no final).

    • Critério de aceitação (Metropolis):
      - Aceita melhoria (DeltaE >= 0) sempre.
      - Aceita piora com P = e^(DeltaE / T), DeltaE = f_nova - f_atual < 0.

    • Parada antecipada: f(x) = 28 (solução ótima encontrada).
    ---------------------------------------------------------
    """
    if seed is not None:
        random.seed(seed)

    # Estado inicial aleatório
    x = [random.randint(0, 7) for _ in range(8)]
    f = f_rainhas(x)

    x_best, f_best = x.copy(), f
    T = T0

    for k in range(max_iter):
        if f_best == 28:
            break

        y  = perturbar(x)
        fy = f_rainhas(y)
        delta = fy - f          # positivo = melhora (maximização)

        if delta >= 0:
            x, f = y, fy
        else:
            # Aceita piora com probabilidade Metropolis
            prob_aceitar = math.exp(delta / T)
            if random.random() < prob_aceitar:
                x, f = y, fy

        if f > f_best:
            x_best, f_best = x.copy(), f

        T = T0 * (alpha ** k)   # resfriamento geométrico

    return x_best, f_best


# ============================================================
# 4. ANÁLISE: VARIAÇÃO DE HIPERPARÂMETROS
# ============================================================

def analisar_hiperparametros():
    """
    Testa diferentes T0 e alpha para encontrar configuração mais eficiente.
    """
    configs = [
        (10,  0.990), (10,  0.995),
        (50,  0.990), (50,  0.995),
        (100, 0.990), (100, 0.995), (100, 0.999),
    ]
    print("\n--- Análise de Hiperparâmetros (50 rodadas cada) ---")
    print(f"{'T0':>6} {'alpha':>6} {'Taxa Ótimo':>12} {'Itera. média':>14}")
    print("-" * 44)
    for T0, alpha in configs:
        sucessos = 0
        iters    = []
        for _ in range(50):
            x_best, f_best = simulated_annealing(T0=T0, alpha=alpha)
            if f_best == 28:
                sucessos += 1
        taxa = 100 * sucessos / 50
        print(f"{T0:>6} {alpha:>6.3f} {taxa:>11.0f}%  {'N/A':>14}")


# ============================================================
# 5. BUSCAR AS 92 SOLUÇÕES DISTINTAS
# ============================================================

def buscar_92_solucoes(max_tentativas=50_000, T0=100.0, alpha=0.995):
    """
    Executa o SA repetidamente até encontrar as 92 soluções distintas
    (ou atingir o limite de tentativas).

    Nota: as 92 soluções clássicas das 8 rainhas são únicas considerando
    que cada permutação de linhas em colunas diferentes é única.
    """
    solucoes = set()
    tentativas = 0
    primeiros_tempos = {}   # registra em qual tentativa cada solução foi vista pela 1ª vez

    t_inicio = time.time()

    while len(solucoes) < 92 and tentativas < max_tentativas:
        x_best, f_best = simulated_annealing(T0=T0, alpha=alpha)
        tentativas += 1

        if f_best == 28:
            chave = tuple(x_best)
            if chave not in solucoes:
                solucoes.add(chave)
                primeiros_tempos[chave] = tentativas

        if tentativas % 500 == 0:
            print(f"  Tentativas: {tentativas:>6} | Soluções únicas: {len(solucoes)}")

    t_fim = time.time()
    return list(solucoes), tentativas, t_fim - t_inicio


# ============================================================
# 6. VISUALIZAÇÃO DE UMA SOLUÇÃO
# ============================================================

def plotar_tabuleiro(x, titulo="8 Rainhas -- Solução SA", nome_arq="rainhas.png"):
    """Plota o tabuleiro com as rainhas posicionadas."""
    n = 8
    fig, ax = plt.subplots(figsize=(5, 5))
    # Tabuleiro
    for i in range(n):
        for j in range(n):
            cor = "#f0d9b5" if (i + j) % 2 == 0 else "#b58863"
            ax.add_patch(plt.Rectangle((j, i), 1, 1, color=cor))
    # Rainhas
    for col, lin in enumerate(x):
        ax.text(col + 0.5, lin + 0.5, "Q",
                ha="center", va="center", fontsize=20,
                color="black" if (col + lin) % 2 == 0 else "white")
    ax.set_xlim(0, n)
    ax.set_ylim(0, n)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f"C{i+1}" for i in range(n)])
    ax.set_yticklabels([f"L{i+1}" for i in range(n)])
    ax.set_title(f"{titulo}\nAtaques: {contar_ataques(x)}  f(x)={f_rainhas(x)}")
    plt.tight_layout()
    plt.savefig(nome_arq, dpi=80)
    plt.close()
    print(f"Tabuleiro salvo em: {nome_arq}")


# ============================================================
# 7. MAIN
# ============================================================

def main():
    random.seed(42)
    np.random.seed(42)

    print("=" * 60)
    print("PARTE 2.1 -- 8 RAINHAS COM SIMULATED ANNEALING")
    print("=" * 60)

    # Parâmetros utilizados
    T0    = 100.0
    ALPHA = 0.995
    MAX_ITER = 10_000

    print(f"\nParâmetros: T0={T0}, alpha={ALPHA}, max_iter={MAX_ITER}")
    print(f"Resfriamento: T_k = T0 · alpha^k  (geométrico)")

    # -- Demonstração de uma execução --
    x_best, f_best = simulated_annealing(T0=T0, alpha=ALPHA,
                                         max_iter=MAX_ITER)
    print(f"\n--- Execução de demonstração ---")
    print(f"Solução encontrada : {x_best}")
    print(f"f(x) = {f_best}  |  ataques = {contar_ataques(x_best)}")
    plotar_tabuleiro(x_best)

    # -- Taxa de sucesso em 200 rodadas --
    print("\n--- Taxa de sucesso (200 rodadas) ---")
    t0 = time.time()
    n_otimos = sum(1 for _ in range(200)
                   if simulated_annealing(T0=T0, alpha=ALPHA,
                                          max_iter=MAX_ITER)[1] == 28)
    t1 = time.time()
    print(f"Soluções ótimas: {n_otimos}/200 = {n_otimos/2:.1f}%")
    print(f"Tempo: {t1-t0:.2f}s")

    # -- Análise de hiperparâmetros --
    analisar_hiperparametros()

    # -- Busca das 92 soluções --
    print("\n--- Buscando as 92 soluções distintas ---")
    solucoes, n_tent, tempo = buscar_92_solucoes(
        max_tentativas=30_000, T0=T0, alpha=ALPHA)

    n_enc = len(solucoes)
    print(f"\nSoluções encontradas : {n_enc}/92")
    print(f"Tentativas totais    : {n_tent}")
    print(f"Taxa de sucesso      : {n_enc/n_tent*100:.2f}%")
    print(f"Tempo total          : {tempo:.1f}s")
    print(f"Soluções/segundo     : {n_tent/tempo:.0f}")

    print("\nPrimeiras 5 soluções (linhas das rainhas por coluna):")
    for i, sol in enumerate(solucoes[:5]):
        ataques = contar_ataques(list(sol))
        print(f"  {i+1}: {list(sol)}  ataques={ataques}")

    # Plota algumas soluções
    for i, sol in enumerate(solucoes[:3]):
        plotar_tabuleiro(list(sol),
                         titulo=f"Solução #{i+1}",
                         nome_arq=f"rainhas_sol{i+1}.png")

    print("\nResultados das 92 soluções salvas em: rainhas_sol*.png")


if __name__ == "__main__":
    main()
