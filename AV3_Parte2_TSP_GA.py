"""
=============================================================
AV3 -- Inteligência Artificial -- UNIFOR
Parte 2.2: Problema do Caixeiro Viajante (TSP 3D) com GA
Dados: CaixeiroGruposGA.csv -- drone visitando pontos 3D
=============================================================
Representação : permutação dos índices dos pontos (rota)
Aptidão       : distância euclidiana total (incluindo retorno)
Ponto 0       : depósito/origem (0, 0, 0)
=============================================================
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


import numpy as np
import pandas as pd
import random
import time
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# ============================================================
# 1. CARREGAMENTO DOS DADOS
# ============================================================

def carregar_cidades(caminho="CaixeiroGruposGA.csv"):
    """
    Carrega o CSV com colunas [x, y, z, grupo].
    Retorna array de coordenadas (N×3) e vetor de grupos (N,).
    Cidade índice 0 = depósito (0, 0, 0, grupo=0).
    """
    df = pd.read_csv(caminho, header=None, names=["x", "y", "z", "grupo"])
    # Garante que o depósito seja o índice 0
    depot_idx = df[df["grupo"] == 0].index[0]
    if depot_idx != 0:
        df = pd.concat([df.iloc[[depot_idx]], df.drop(depot_idx)]).reset_index(drop=True)
    cidades = df[["x", "y", "z"]].values.astype(float)
    grupos  = df["grupo"].values.astype(int)
    return cidades, grupos


# ============================================================
# 2. FUNÇÃO DE APTIDÃO
# ============================================================

def custo_rota(rota, dist_matrix):
    """
    Custo (distância total) de uma rota circular.
    rota: lista de índices na ordem de visita.
    Retorna ao ponto de partida (dist_matrix[último][primeiro]).
    """
    n = len(rota)
    return sum(dist_matrix[rota[i]][rota[(i + 1) % n]] for i in range(n))


def construir_matriz_distancias(cidades):
    """Pré-computa matriz de distâncias euclidianas 3D (N×N)."""
    n = len(cidades)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(cidades[i] - cidades[j])
            D[i, j] = D[j, i] = d
    return D


# ============================================================
# 3. INICIALIZAÇÃO DA POPULAÇÃO
# ============================================================

def criar_populacao(n_pop, n_cidades):
    """
    Cria população inicial com permutações aleatórias.
    Cidade 0 (depósito) é fixada na posição 0 de cada indivíduo.
    """
    base = list(range(1, n_cidades))
    pop  = []
    for _ in range(n_pop):
        ind = base.copy()
        random.shuffle(ind)
        pop.append([0] + ind)
    return pop


# ============================================================
# 4. OPERADORES GENÉTICOS
# ============================================================

def selecao_torneio(fitness, k=3):
    """
    Seleção por torneio de tamanho k.
    Retorna índice do vencedor (menor fitness = melhor).
    """
    candidatos = random.sample(range(len(fitness)), k)
    return min(candidatos, key=lambda i: fitness[i])


def order_crossover(p1, p2):
    """
    Order Crossover (OX) para permutações -- evita cidades repetidas.

    Procedimento:
    1. Copia segmento aleatório [a, b] de p1 para o filho.
    2. Preenche posições restantes (de b+1 em diante, circular) com
       os genes de p2 na ordem em que aparecem, pulando os já copiados.
    3. Depósito (índice 0) permanece fixo na posição 0.
    """
    # Trabalha apenas com genes 1..N-1 (exclui depósito)
    g1 = p1[1:]
    g2 = p2[1:]
    m  = len(g1)

    # Dois pontos de corte
    a = random.randint(0, m - 2)
    b = random.randint(a + 1, m - 1)

    # Filho começa vazio
    filho = [None] * m
    filho[a : b + 1] = g1[a : b + 1]
    presentes = set(g1[a : b + 1])

    # Sequência de p2 sem os genes já copiados
    seq_p2 = [gene for gene in g2 if gene not in presentes]

    # Posições livres na ordem: b+1, b+2, ..., m-1, 0, 1, ..., a-1
    posicoes = [(b + 1 + i) % m for i in range(m - (b - a + 1))]
    for pos, gene in zip(posicoes, seq_p2):
        filho[pos] = gene

    return [0] + filho


def mutacao_swap(individuo, prob_mut=0.01):
    """
    Mutação por troca (swap) de dois genes com probabilidade prob_mut
    por gene (média de prob_mut × (N-1) mutações por indivíduo).
    Depósito (posição 0) nunca é trocado.
    """
    ind = individuo.copy()
    n   = len(ind)
    for i in range(1, n):
        if random.random() < prob_mut:
            j = random.randint(1, n - 1)
            ind[i], ind[j] = ind[j], ind[i]
    return ind


# ============================================================
# 5. ALGORITMO GENÉTICO
# ============================================================

def algoritmo_genetico_tsp(dist_matrix, n_pop=100, max_gen=500,
                            prob_mut=0.01, n_elites=5, k_torneio=3,
                            paciencia=50, verbose=True):
    """
    GA para TSP com:
    ---------------------------------------------------------
    • Seleção: torneio de tamanho k_torneio=3
    • Recombinação: Order Crossover (OX) em 100% dos filhos
    • Mutação: swap por gene, prob_mut=0.01
    • Elitismo: n_elites=5 melhores preservados
    • Parada: max_gen gerações OU sem melhora por 'paciencia' gerações
    ---------------------------------------------------------

    Justificativa dos parâmetros:
    - n_pop=100: equilíbrio entre diversidade e custo computacional
      para 161 cidades.
    - n_elites=5 (5%): evita perder boas soluções sem comprometer
      diversidade.
    - prob_mut=0.01: ~1.6 mutações por indivíduo por geração
      (161 cidades × 0.01 ~= 1.6).
    """
    n_cidades = dist_matrix.shape[0]

    # Inicialização
    pop     = criar_populacao(n_pop, n_cidades)
    fitness = [custo_rota(ind, dist_matrix) for ind in pop]

    melhor_custo = min(fitness)
    melhor_rota  = pop[fitness.index(melhor_custo)].copy()
    historico    = [melhor_custo]
    sem_melhora  = 0
    gen_parada   = 0

    for gen in range(max_gen):
        nova_pop = []

        # -- Elitismo --
        idx_ord = sorted(range(n_pop), key=lambda i: fitness[i])
        for i in range(n_elites):
            nova_pop.append(pop[idx_ord[i]].copy())

        # -- Geração de filhos --
        while len(nova_pop) < n_pop:
            i1 = selecao_torneio(fitness, k_torneio)
            i2 = selecao_torneio(fitness, k_torneio)
            filho = order_crossover(pop[i1], pop[i2])
            filho = mutacao_swap(filho, prob_mut)
            nova_pop.append(filho)

        pop     = nova_pop
        fitness = [custo_rota(ind, dist_matrix) for ind in pop]

        melhor_atual = min(fitness)
        historico.append(melhor_atual)

        if melhor_atual < melhor_custo:
            melhor_custo = melhor_atual
            melhor_rota  = pop[fitness.index(melhor_atual)].copy()
            sem_melhora  = 0
        else:
            sem_melhora += 1

        if verbose and gen % 50 == 0:
            print(f"  Geração {gen:>4}: melhor custo = {melhor_custo:.2f}")

        # Parada antecipada por estagnação
        if sem_melhora >= paciencia:
            gen_parada = gen
            break
    else:
        gen_parada = max_gen

    return melhor_rota, melhor_custo, historico, gen_parada


# ============================================================
# 6. MODA DE GERAÇÕES
# ============================================================

def moda_geracoes(dist_matrix, n_rodadas=10, **kw_ga):
    """
    Executa o GA múltiplas vezes e retorna a moda do número de gerações
    até convergência (critério de parada por estagnação).
    """
    geracoes = []
    custos   = []
    for r in range(n_rodadas):
        _, custo, _, gen = algoritmo_genetico_tsp(dist_matrix,
                                                   verbose=False, **kw_ga)
        geracoes.append(gen)
        custos.append(custo)
        print(f"  Rodada {r+1:>2}: gen={gen}  custo={custo:.2f}")

    from collections import Counter
    moda_gen = Counter(geracoes).most_common(1)[0][0]
    return moda_gen, geracoes, custos


# ============================================================
# 7. VISUALIZAÇÕES
# ============================================================

def plotar_convergencia(historico, titulo="Convergência do GA -- TSP"):
    """Plota curva de convergência (custo × geração)."""
    plt.figure(figsize=(8, 4))
    plt.plot(historico, color="steelblue", linewidth=1.5)
    plt.xlabel("Geração")
    plt.ylabel("Melhor custo (distância total)")
    plt.title(titulo)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("convergencia_tsp.png", dpi=80)
    plt.close()
    print("Gráfico salvo: convergencia_tsp.png")


def plotar_rota_3d(melhor_rota, cidades, grupos, titulo="Rota do drone (TSP 3D)"):
    """Plota a rota ótima no espaço 3D com cores por grupo."""
    fig = plt.figure(figsize=(10, 7))
    ax  = fig.add_subplot(111, projection="3d")

    cores_grupo = {0: "black", 1: "steelblue", 2: "orange", 3: "green", 4: "red"}
    labels_grupo = {0: "Depósito", 1: "Cluster 1", 2: "Cluster 2",
                    3: "Cluster 3", 4: "Cluster 4"}
    plotados = set()
    for idx in range(len(cidades)):
        g = grupos[idx]
        label = labels_grupo[g] if g not in plotados else ""
        plotados.add(g)
        ax.scatter(*cidades[idx], color=cores_grupo[g], s=20,
                   label=label, alpha=0.7)

    # Rota
    for i in range(len(melhor_rota)):
        c1 = cidades[melhor_rota[i]]
        c2 = cidades[melhor_rota[(i + 1) % len(melhor_rota)]]
        ax.plot([c1[0], c2[0]], [c1[1], c2[1]], [c1[2], c2[2]],
                "k-", alpha=0.2, linewidth=0.5)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(titulo)
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig("rota_tsp_3d.png", dpi=80)
    plt.close()
    print("Gráfico salvo: rota_tsp_3d.png")


def plotar_comparacao_elitismo(dist_matrix):
    """Compara GA com e sem elitismo para validar o benefício."""
    print("\n--- Comparação: Com vs Sem Elitismo (5 rodadas cada) ---")
    custos_com = []
    custos_sem = []
    for _ in range(5):
        _, c, _, _ = algoritmo_genetico_tsp(dist_matrix, n_elites=5,
                                             verbose=False, paciencia=50)
        custos_com.append(c)
        _, c, _, _ = algoritmo_genetico_tsp(dist_matrix, n_elites=0,
                                             verbose=False, paciencia=50)
        custos_sem.append(c)
    print(f"  Com elitismo (Ne=5): média={np.mean(custos_com):.2f}  "
          f"std={np.std(custos_com):.2f}")
    print(f"  Sem elitismo       : média={np.mean(custos_sem):.2f}  "
          f"std={np.std(custos_sem):.2f}")


# ============================================================
# 8. MAIN
# ============================================================

def main():
    random.seed(42)
    np.random.seed(42)

    print("=" * 65)
    print("PARTE 2.2 -- TSP 3D COM ALGORITMO GENÉTICO")
    print("=" * 65)

    # -- Carregamento --
    cidades, grupos = carregar_cidades("CaixeiroGruposGA.csv")
    n = len(cidades)
    print(f"\nCidades carregadas : {n}")
    print(f"Distribuição por grupo:")
    for g in sorted(set(grupos)):
        cnt = (grupos == g).sum()
        print(f"  Grupo {g}: {cnt} cidade(s)")

    # -- Matriz de distâncias --
    print("\nCalculando matriz de distâncias...")
    t0 = time.time()
    D = construir_matriz_distancias(cidades)
    print(f"  Matriz {n}×{n} calculada em {time.time()-t0:.2f}s")

    # -- Parâmetros do GA --
    PARAMS_GA = dict(
        n_pop=100, max_gen=500, prob_mut=0.01,
        n_elites=5, k_torneio=3, paciencia=50
    )
    print(f"\nParâmetros do GA: {PARAMS_GA}")

    # -- Execução principal --
    print("\n--- Execução principal ---")
    t0 = time.time()
    melhor_rota, melhor_custo, historico, gen_parada = algoritmo_genetico_tsp(
        D, verbose=True, **PARAMS_GA)
    t1 = time.time()

    print(f"\nResultado:")
    print(f"  Melhor custo encontrado : {melhor_custo:.4f}")
    print(f"  Parou na geração        : {gen_parada}")
    print(f"  Tempo total             : {t1-t0:.2f}s")
    print(f"  Primeiras 10 cidades    : {melhor_rota[:10]}")

    # -- Moda de gerações (10 rodadas) --
    print("\n--- Moda de gerações até solução aceitável (10 rodadas) ---")
    moda, gens, custos = moda_geracoes(D, n_rodadas=10, **PARAMS_GA)
    print(f"\n  Moda de gerações: {moda}")
    print(f"  Custos: mín={min(custos):.2f}  máx={max(custos):.2f}"
          f"  média={np.mean(custos):.2f}")
    print(f"  Gerações: {gens}")

    # -- Elitismo --
    plotar_comparacao_elitismo(D)

    # -- Gráficos --
    plotar_convergencia(historico)
    plotar_rota_3d(melhor_rota, cidades, grupos)

    print("\nArquivos gerados: convergencia_tsp.png  |  rota_tsp_3d.png")


if __name__ == "__main__":
    main()
