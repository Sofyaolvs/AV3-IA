"""
=============================================================
AV3 -- Inteligência Artificial -- UNIFOR
Parte 2.3: Comparação de Métodos -- Rastrigin n=50
=============================================================
Problema : f(x) = 10·n + _[ xi² - 10·cos(pi·xi) ]
           n = 50, xi _ [-5.12, 5.12]
           Ótimo global: f = 0 em x = (0,...,0)

Método 1 : GA não-canônico com SBX (eta=1) + mutação gaussiana
Método 2 : LRS (melhor busca local da Parte 1 para funções contínuas)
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


# ============================================================
# 1. FUNÇÃO OBJETIVO -- Rastrigin n-dimensional
# ============================================================

def rastrigin_nd(x):
    """
    Rastrigin n-dimensional (variante com cos(pi·xi)).
    f(x) = 10·n + _[ xi² - 10·cos(pi·xi) ]
    Domínio: xi _ [-5.12, 5.12], ótimo = 0 em x=0.
    """
    n = len(x)
    return 10 * n + sum(xi ** 2 - 10 * math.cos(math.pi * xi) for xi in x)


DOMINIO_N50  = [(-5.12, 5.12)] * 50
N_DIM        = 50
OTIMO_TEORICO = 0.0


# ============================================================
# 2. MÉTODO 2 -- LRS (da Parte 1, adaptado para n-dimensional)
# ============================================================

def lrs_nd(func, dom, sigma=1.0, max_iter=50_000, paciencia=500):
    """
    Local Random Search para domínio n-dimensional.
    Perturbação: y = x_best + N(0, sigma·I)
    Rejeita candidatos fora do domínio.
    Maximiza iterações para compensar a alta dimensionalidade.
    """
    n = len(dom)
    x_best = np.array([np.random.uniform(d[0], d[1]) for d in dom])
    f_best = func(x_best)
    sem_melhora = 0

    for _ in range(max_iter):
        y = x_best + np.random.normal(0.0, sigma, n)
        # Restrição de caixa (rejeição)
        if not all(dom[i][0] <= y[i] <= dom[i][1] for i in range(n)):
            sem_melhora += 1
            if sem_melhora >= paciencia:
                break
            continue
        fy = func(y)
        if fy < f_best:            # minimização
            x_best, f_best = y.copy(), fy
            sem_melhora = 0
        else:
            sem_melhora += 1
        if sem_melhora >= paciencia:
            break

    return x_best, f_best


# ============================================================
# 3. MÉTODO 1 -- GA com SBX + Mutação Gaussiana
# ============================================================

def sbx_crossover(p1, p2, dom, eta=1.0):
    """
    Simulated Binary Crossover (SBX) com índice de distribuição eta.

    Para cada gene:
    1. Gera u ~ Uniform(0, 1).
    2. Calcula fator de espalhamento beta:
       beta = (2u)^(1/(eta+1))          se u <= 0.5
       beta = (1/(2(1-u)))^(1/(eta+1))  se u > 0.5
    3. Filhos:
       c1 = 0.5·((1+beta)·p1_i + (1-beta)·p2_i)
       c2 = 0.5·((1-beta)·p1_i + (1+beta)·p2_i)
    4. Aplica restrição de caixa (clip).

    Com eta=1: expoente = 1/2 -> beta pode variar bastante -> alta exploração.
    """
    n = len(p1)
    c1 = np.empty(n)
    c2 = np.empty(n)
    exp = 1.0 / (eta + 1.0)

    for i in range(n):
        u = random.random()
        beta = (2 * u) ** exp if u <= 0.5 else (1.0 / (2 * (1 - u))) ** exp
        c1[i] = 0.5 * ((1 + beta) * p1[i] + (1 - beta) * p2[i])
        c2[i] = 0.5 * ((1 - beta) * p1[i] + (1 + beta) * p2[i])
        c1[i] = np.clip(c1[i], dom[i][0], dom[i][1])
        c2[i] = np.clip(c2[i], dom[i][0], dom[i][1])

    return c1, c2


def mutacao_gaussiana(ind, dom, sigma_mut=0.3, prob_mut=0.05):
    """
    Mutação gaussiana: adiciona N(0, sigma_mut) a cada gene com prob prob_mut.
    Aplica restrição de caixa por clipping.
    """
    filho = ind.copy()
    n = len(filho)
    for i in range(n):
        if random.random() < prob_mut:
            filho[i] += np.random.normal(0.0, sigma_mut)
            filho[i] = np.clip(filho[i], dom[i][0], dom[i][1])
    return filho


def ga_sbx(func, dom, n_pop=100, max_gen=500, eta=1.0,
            sigma_mut=0.3, prob_mut=0.05, n_elites=5,
            k_torneio=3, paciencia=100, verbose=False):
    """
    GA não-canônico para otimização contínua (minimização).

    Decisões de projeto:
    ---------------------------------------------------------
    • SBX (eta=1): operador de recombinação para contínuo que respeita
      o domínio e produz filhos próximos aos pais com eta pequeno.
    • Mutação gaussiana (sigma=0.3): perturbação suave, mantém soluções
      dentro de regiões promissoras.
    • prob_mut=0.05: ~2-3 genes mutados por indivíduo (50 dim × 0.05 ~= 2.5).
    • n_pop=100: tamanho padrão, analisamos 50, 100, 200 para comparar.
    • Elitismo Ne=5: preserva as 5 melhores soluções.
    ---------------------------------------------------------
    """
    n = len(dom)
    # Inicializa população aleatória
    pop     = [np.array([np.random.uniform(d[0], d[1]) for d in dom])
               for _ in range(n_pop)]
    fitness = [func(ind) for ind in pop]

    melhor_custo = min(fitness)
    melhor_ind   = pop[fitness.index(melhor_custo)].copy()
    historico    = [melhor_custo]
    sem_melhora  = 0
    gen_final    = 0

    for gen in range(max_gen):
        nova_pop = []

        # Elitismo
        idx_ord = sorted(range(n_pop), key=lambda i: fitness[i])
        for i in range(n_elites):
            nova_pop.append(pop[idx_ord[i]].copy())

        # Geração de filhos por SBX + mutação
        while len(nova_pop) < n_pop:
            # Seleção por torneio (minimização -> menor é melhor)
            cands1 = random.sample(range(n_pop), k_torneio)
            cands2 = random.sample(range(n_pop), k_torneio)
            i1 = min(cands1, key=lambda i: fitness[i])
            i2 = min(cands2, key=lambda i: fitness[i])

            c1, c2 = sbx_crossover(pop[i1], pop[i2], dom, eta)
            c1 = mutacao_gaussiana(c1, dom, sigma_mut, prob_mut)
            c2 = mutacao_gaussiana(c2, dom, sigma_mut, prob_mut)
            nova_pop.extend([c1, c2])

        pop     = nova_pop[:n_pop]
        fitness = [func(ind) for ind in pop]

        melhor_atual = min(fitness)
        historico.append(melhor_atual)

        if melhor_atual < melhor_custo:
            melhor_custo = melhor_atual
            melhor_ind   = pop[fitness.index(melhor_atual)].copy()
            sem_melhora  = 0
        else:
            sem_melhora += 1

        if verbose and gen % 50 == 0:
            print(f"  Gen {gen:>4}: f_melhor = {melhor_custo:.6f}")

        if sem_melhora >= paciencia:
            gen_final = gen
            break
    else:
        gen_final = max_gen

    return melhor_ind, melhor_custo, historico, gen_final


# ============================================================
# 4. ANÁLISE: TAMANHO DE POPULAÇÃO
# ============================================================

def analisar_tamanho_populacao(n_rodadas=5):
    """
    Compara diferentes tamanhos de população no GA.
    Avalia custo computacional vs qualidade de solução.
    """
    print("\n--- Análise de Tamanho de População (GA) ---")
    print(f"{'N_pop':>6} {'Custo Médio':>12} {'Std':>8} "
          f"{'Gerações Médias':>16} {'Tempo (s)':>10}")
    print("-" * 56)

    resultados = {}
    for n_pop in [50, 100, 200]:
        custos = []
        gens   = []
        t0 = time.time()
        for _ in range(n_rodadas):
            _, c, _, g = ga_sbx(rastrigin_nd, DOMINIO_N50,
                                  n_pop=n_pop, max_gen=300,
                                  paciencia=80, verbose=False)
            custos.append(c)
            gens.append(g)
        t1 = time.time()
        media_c = np.mean(custos)
        std_c   = np.std(custos)
        media_g = np.mean(gens)
        tempo   = t1 - t0
        print(f"{n_pop:>6} {media_c:>12.4f} {std_c:>8.4f}"
              f" {media_g:>16.1f} {tempo:>10.2f}")
        resultados[n_pop] = (media_c, std_c, media_g, tempo)

    return resultados


# ============================================================
# 5. EXECUÇÃO COMPARATIVA
# ============================================================

def comparar_metodos(n_rodadas=10):
    """
    Compara GA (SBX) e LRS no Rastrigin n=50.
    Métricas: custo médio, desvio padrão, tempo médio.
    """
    print("\n--- Comparação GA (SBX) vs LRS -- Rastrigin n=50 ---")
    print(f"{'Método':>12} {'Mín':>10} {'Média':>10} "
          f"{'Std':>8} {'Tempo(s)':>10}")
    print("-" * 54)

    resultados = {}

    for nome, func_exec in [
        ("GA (SBX)",  lambda: ga_sbx(rastrigin_nd, DOMINIO_N50,
                                      n_pop=100, max_gen=300,
                                      paciencia=80, verbose=False)),
        ("LRS",       lambda: lrs_nd(rastrigin_nd, DOMINIO_N50,
                                     sigma=0.5, max_iter=30_000,
                                     paciencia=500)),
    ]:
        custos = []
        t0 = time.time()
        for _ in range(n_rodadas):
            resultado = func_exec()
            # Ambas retornam (x_best, f_best, ...)
            f = resultado[1]
            custos.append(f)
        t1 = time.time()
        tempo = (t1 - t0) / n_rodadas
        print(f"{nome:>12} {min(custos):>10.4f} {np.mean(custos):>10.4f}"
              f" {np.std(custos):>8.4f} {tempo:>10.2f}")
        resultados[nome] = custos

    return resultados


# ============================================================
# 6. VISUALIZAÇÕES
# ============================================================

def plotar_convergencia_comparacao(hist_ga, hist_lrs_simulado=None):
    """Plota convergência do GA e LRS no Rastrigin n=50."""
    plt.figure(figsize=(9, 5))
    plt.plot(hist_ga, color="steelblue", linewidth=2, label="GA (SBX)")
    if hist_lrs_simulado:
        plt.plot(hist_lrs_simulado, color="orange",
                 linewidth=2, label="LRS", linestyle="--")
    plt.axhline(y=OTIMO_TEORICO, color="red", linestyle=":",
                label=f"Ótimo = {OTIMO_TEORICO}")
    plt.xlabel("Geração / Iteração (×100)")
    plt.ylabel("f(x*) -- Melhor valor")
    plt.title("Convergência -- Rastrigin n=50\nGA(SBX) vs LRS")
    plt.legend()
    plt.yscale("log")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("convergencia_comparacao.png", dpi=80)
    plt.close()
    print("Gráfico salvo: convergencia_comparacao.png")


def plotar_boxplot(resultados):
    """Box-plot comparando distribuições de custo."""
    fig, ax = plt.subplots(figsize=(7, 5))
    dados   = [resultados[k] for k in resultados]
    labels  = list(resultados.keys())
    bp = ax.boxplot(dados, labels=labels, patch_artist=True)
    cores = ["steelblue", "orange"]
    for patch, cor in zip(bp["boxes"], cores):
        patch.set_facecolor(cor)
    ax.set_ylabel("f(x*) -- Custo final")
    ax.set_title("Comparação de Métodos -- Rastrigin n=50\n(10 rodadas)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("boxplot_comparacao.png", dpi=80)
    plt.close()
    print("Gráfico salvo: boxplot_comparacao.png")


# ============================================================
# 7. MAIN
# ============================================================

def main():
    random.seed(42)
    np.random.seed(42)

    print("=" * 65)
    print("PARTE 2.3 -- COMPARAÇÃO DE MÉTODOS")
    print("Rastrigin n=50 | GA (SBX, eta=1) vs LRS")
    print("=" * 65)
    print(f"\nDimensão     : n = {N_DIM}")
    print(f"Domínio      : [-5.12, 5.12]^{N_DIM}")
    print(f"Ótimo teórico: {OTIMO_TEORICO}")

    # -- Análise de tamanho de população --
    res_pop = analisar_tamanho_populacao(n_rodadas=5)

    # -- Execução principal do GA --
    print("\n--- GA Principal (n_pop=100) -- execução detalhada ---")
    t0 = time.time()
    x_ga, f_ga, hist_ga, gen_ga = ga_sbx(
        rastrigin_nd, DOMINIO_N50,
        n_pop=100, max_gen=500, eta=1.0,
        sigma_mut=0.3, prob_mut=0.05,
        n_elites=5, k_torneio=3,
        paciencia=100, verbose=True
    )
    t1 = time.time()
    print(f"\nGA  -> f(x*) = {f_ga:.6f}  |  gerações = {gen_ga}"
          f"  |  tempo = {t1-t0:.2f}s")

    # -- Execução principal do LRS --
    print("\n--- LRS Principal ---")
    t0 = time.time()
    x_lrs, f_lrs = lrs_nd(rastrigin_nd, DOMINIO_N50,
                            sigma=0.5, max_iter=50_000, paciencia=500)
    t1 = time.time()
    print(f"LRS -> f(x*) = {f_lrs:.6f}  |  tempo = {t1-t0:.2f}s")

    # -- Comparação estatística (10 rodadas) --
    resultados = comparar_metodos(n_rodadas=10)

    # -- Visualizações --
    plotar_convergencia_comparacao(hist_ga)
    plotar_boxplot(resultados)

    print("\n--- Resumo ---")
    print(f"GA  -> melhor: {min(resultados['GA (SBX)']):.4f}"
          f"  média: {np.mean(resultados['GA (SBX)']):.4f}")
    print(f"LRS -> melhor: {min(resultados['LRS']):.4f}"
          f"  média: {np.mean(resultados['LRS']):.4f}")

    melhor_metodo = ("GA (SBX)" if np.mean(resultados["GA (SBX)"]) <
                     np.mean(resultados["LRS"]) else "LRS")
    print(f"\nMelhor método (menor média): {melhor_metodo}")
    print("\nArquivos gerados: convergencia_comparacao.png  |  boxplot_comparacao.png")


if __name__ == "__main__":
    main()
