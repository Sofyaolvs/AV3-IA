"""
=============================================================
AV3 -- Inteligência Artificial -- UNIFOR
Parte 1: Otimização Contínua
Algoritmos: Hill Climbing | LRS | GRS
Funções: F1-F6 | 100 rodadas | 1000 iterações
=============================================================
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time
from collections import Counter
import warnings
warnings.filterwarnings("ignore")


# ============================================================
# 1. FUNÇÕES OBJETIVO
# ============================================================

def f1(x):
    """F1: Minimizar  x1² + x2²   (Esfera)
    Domínio: [-100, 100]²  |  Ótimo global: 0 em (0, 0)
    """
    return x[0] ** 2 + x[1] ** 2


def f2(x):
    """F2: Maximizar  e^(-(x1²+x2²)) + 2·e^(-((x1-1.7)²+(x2-1.7)²))
    Domínio: x1_[-2,4], x2_[-2,5]  |  Ótimo ~= 2.003 em (1.7, 1.7)
    """
    return (np.exp(-(x[0] ** 2 + x[1] ** 2))
            + 2.0 * np.exp(-((x[0] - 1.7) ** 2 + (x[1] - 1.7) ** 2)))


def f3(x):
    """F3: Minimizar  Ackley
    Domínio: [-8, 8]²  |  Ótimo global: 0 em (0, 0)
    """
    n = 2
    soma_sq  = (x[0] ** 2 + x[1] ** 2) / n
    soma_cos = (np.cos(2 * np.pi * x[0]) + np.cos(2 * np.pi * x[1])) / n
    return -20.0 * np.exp(-0.2 * np.sqrt(soma_sq)) - np.exp(soma_cos) + 20.0 + np.e


def f4(x):
    """F4: Minimizar  Rastrigin
    Domínio: [-5.12, 5.12]²  |  Ótimo global: 0 em (0, 0)
    """
    return (x[0] ** 2 - 10 * np.cos(2 * np.pi * x[0]) + 10
            + x[1] ** 2 - 10 * np.cos(2 * np.pi * x[1]) + 10)


def f5(x):
    """F5: Maximizar  x1·cos(x1)/20 + 2·e^(-(x1²)-(x2-1)²) + 0.01·x1·x2
    Domínio: [-10, 10]²
    """
    return (x[0] * np.cos(x[0]) / 20.0
            + 2.0 * np.exp(-x[0] ** 2 - (x[1] - 1) ** 2)
            + 0.01 * x[0] * x[1])


def f6(x):
    """F6: Maximizar  x1·sin(4pix1) - x2·sin(4pix2+pi) + 1
    Domínio: x1,x2_[-1, 3]
    """
    return (x[0] * np.sin(4 * np.pi * x[0])
            - x[1] * np.sin(4 * np.pi * x[1] + np.pi) + 1)


# Registro de todos os problemas
PROBLEMAS = [
    {"id": "F1", "nome": "Esfera",
     "func": f1, "dom": [(-100, 100), (-100, 100)],
     "modo": "min", "otimo": 0.0},
    {"id": "F2", "nome": "Gaussiana Dupla",
     "func": f2, "dom": [(-2, 4), (-2, 5)],
     "modo": "max", "otimo": 2.003},
    {"id": "F3", "nome": "Ackley",
     "func": f3, "dom": [(-8, 8), (-8, 8)],
     "modo": "min", "otimo": 0.0},
    {"id": "F4", "nome": "Rastrigin 2D",
     "func": f4, "dom": [(-5.12, 5.12), (-5.12, 5.12)],
     "modo": "min", "otimo": 0.0},
    {"id": "F5", "nome": "Complexa",
     "func": f5, "dom": [(-10, 10), (-10, 10)],
     "modo": "max", "otimo": None},
    {"id": "F6", "nome": "Senoidal",
     "func": f6, "dom": [(-1, 3), (-1, 3)],
     "modo": "max", "otimo": None},
]


# ============================================================
# 2. UTILITÁRIOS
# ============================================================

def eh_melhor(novo, atual, modo):
    """Retorna True se 'novo' é melhor que 'atual' dado o modo."""
    return novo < atual if modo == "min" else novo > atual


def dentro_dominio(x, dom):
    """Verifica restrição de caixa."""
    return all(dom[i][0] <= x[i] <= dom[i][1] for i in range(len(x)))


def calcular_moda(valores, casas=4):
    """Moda por arredondamento -- adequada para floats de experimentos."""
    arred = [round(float(v), casas) for v in valores]
    mais_comum = Counter(arred).most_common(1)[0][0]
    return mais_comum


# ============================================================
# 3. ALGORITMOS (implementados do zero)
# ============================================================

def hill_climbing(func, dom, modo,
                  epsilon=0.1, max_iter=1000, paciencia=100):
    """
    Hill Climbing Estocástico (Subida de Encosta).

    Decisões de projeto:
    - Ponto inicial: limite inferior do domínio (determinístico).
    - Vizinhança: uniforme em [x_i - eps, x_i + eps] _ domínio (restrição
      de caixa aplicada diretamente na geração do candidato).
    - Aceita somente melhorias (sem critério probabilístico de piora).
    - Parada: max_iter atingido OU 'paciencia' iterações sem melhoria.
    """
    n = len(dom)
    x_best = np.array([d[0] for d in dom], dtype=float)   # limite inferior
    f_best = func(x_best)
    sem_melhora = 0

    for _ in range(max_iter):
        # Gera candidato na vizinhança com restrição de caixa
        y = np.array([
            np.random.uniform(
                max(dom[i][0], x_best[i] - epsilon),
                min(dom[i][1], x_best[i] + epsilon)
            ) for i in range(n)
        ])
        fy = func(y)

        if eh_melhor(fy, f_best, modo):
            x_best, f_best = y.copy(), fy
            sem_melhora = 0
        else:
            sem_melhora += 1

        if sem_melhora >= paciencia:
            break

    return x_best, f_best


def lrs(func, dom, modo,
        sigma=0.5, max_iter=1000, paciencia=100):
    """
    Local Random Search (LRS).

    Decisões de projeto:
    - Ponto inicial: sorteio uniforme em todo o domínio (exploração global
      no início).
    - Perturbação: y = x_best + N(0, sigma) -- gaussiana isotropica.
    - Candidatos fora do domínio são REJEITADOS (contam para paciência).
    - Aceita somente melhorias.
    """
    n = len(dom)
    x_best = np.array([np.random.uniform(d[0], d[1]) for d in dom])
    f_best = func(x_best)
    sem_melhora = 0

    for _ in range(max_iter):
        y = x_best + np.random.normal(0.0, sigma, n)

        # Rejeita se fora do domínio
        if not dentro_dominio(y, dom):
            sem_melhora += 1
            if sem_melhora >= paciencia:
                break
            continue

        fy = func(y)
        if eh_melhor(fy, f_best, modo):
            x_best, f_best = y.copy(), fy
            sem_melhora = 0
        else:
            sem_melhora += 1

        if sem_melhora >= paciencia:
            break

    return x_best, f_best


def grs(func, dom, modo,
        max_iter=1000, paciencia=100):
    """
    Global Random Search (GRS).

    Decisões de projeto:
    - Candidato gerado SEMPRE por uniforme em todo o domínio, ignorando
      x_best -- busca puramente global, sem memória de localização.
    - Aceita somente melhorias.
    - sigma não existe (o 'raio de busca' é o próprio domínio).
    """
    n = len(dom)
    x_best = np.array([np.random.uniform(d[0], d[1]) for d in dom])
    f_best = func(x_best)
    sem_melhora = 0

    for _ in range(max_iter):
        y = np.array([np.random.uniform(d[0], d[1]) for d in dom])
        fy = func(y)

        if eh_melhor(fy, f_best, modo):
            x_best, f_best = y.copy(), fy
            sem_melhora = 0
        else:
            sem_melhora += 1

        if sem_melhora >= paciencia:
            break

    return x_best, f_best


# ============================================================
# 4. EXPERIMENTOS
# ============================================================

def rodar_n_vezes(algo, func, dom, modo, n=100, **kw):
    """Executa o algoritmo n vezes e retorna lista de f_best."""
    return [algo(func, dom, modo, **kw)[1] for _ in range(n)]


# ============================================================
# 5. BUSCA DO MENOR HIPERPARÂMETRO QUE ENCONTRA O ÓTIMO
# ============================================================

def buscar_menor_epsilon(func, dom, modo, otimo, tol=0.5,
                         candidatos=None, n_rodadas=30):
    """
    Varre uma lista de epsilons (crescente) e retorna o menor que faz
    o HC encontrar o ótimo (moda dentro de 'tol' do valor ótimo).
    """
    if candidatos is None:
        candidatos = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
    for eps in candidatos:
        res = rodar_n_vezes(hill_climbing, func, dom, modo,
                            n=n_rodadas, epsilon=eps, paciencia=200)
        moda = calcular_moda(res, casas=2)
        if abs(moda - otimo) <= tol:
            return eps, moda
    return candidatos[-1], calcular_moda(
        rodar_n_vezes(hill_climbing, func, dom, modo,
                      n=n_rodadas, epsilon=candidatos[-1], paciencia=200),
        casas=2
    )


def buscar_menor_sigma(func, dom, modo, otimo, tol=0.5,
                       candidatos=None, n_rodadas=30):
    """Idem para o LRS (parâmetro sigma)."""
    if candidatos is None:
        candidatos = [0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
    for sig in candidatos:
        res = rodar_n_vezes(lrs, func, dom, modo,
                            n=n_rodadas, sigma=sig, paciencia=200)
        moda = calcular_moda(res, casas=2)
        if abs(moda - otimo) <= tol:
            return sig, moda
    return candidatos[-1], calcular_moda(
        rodar_n_vezes(lrs, func, dom, modo,
                      n=n_rodadas, sigma=candidatos[-1], paciencia=200),
        casas=2
    )


# ============================================================
# 6. EXECUÇÃO PRINCIPAL
# ============================================================

# Hiperparâmetros determinados por análise prévia
# (domínio grande -> eps/sigma maior; multimodal -> eps menor para precisão)
PARAMS = {
    # id  :  epsilon HC   sigma LRS
    "F1"  : (5.0,          15.0),
    "F2"  : (0.1,           0.5),
    "F3"  : (0.5,           1.5),
    "F4"  : (0.1,           1.0),
    "F5"  : (0.5,           2.0),
    "F6"  : (0.05,          0.3),
}

N_RODADAS   = 100
MAX_ITER    = 1000
PACIENCIA   = 100


def main():
    np.random.seed(42)
    print("=" * 72)
    print("PARTE 1 -- OTIMIZAÇÃO CONTÍNUA")
    print(f"Rodadas={N_RODADAS} | MaxIter={MAX_ITER} | Paciência={PACIENCIA}")
    print("=" * 72)

    linhas_tabela = []
    hist_eps   = {}   # armazena menor eps encontrado
    hist_sigma = {}   # armazena menor sigma encontrado

    for prob in PROBLEMAS:
        pid   = prob["id"]
        nome  = prob["nome"]
        func  = prob["func"]
        dom   = prob["dom"]
        modo  = prob["modo"]
        otimo = prob["otimo"]

        eps, sig = PARAMS[pid]

        print(f"\n{'-'*60}")
        print(f"[{pid}] {nome}  |  modo={modo.upper()}"
              f"  |  eps={eps}  sigma={sig}")
        print(f"Domínio: {dom}")
        if otimo is not None:
            print(f"Ótimo teórico: {otimo}")

        t0 = time.time()

        # --- HC ---
        res_hc = rodar_n_vezes(hill_climbing, func, dom, modo,
                               n=N_RODADAS, epsilon=eps,
                               max_iter=MAX_ITER, paciencia=PACIENCIA)
        # --- LRS ---
        res_lrs = rodar_n_vezes(lrs, func, dom, modo,
                                n=N_RODADAS, sigma=sig,
                                max_iter=MAX_ITER, paciencia=PACIENCIA)
        # --- GRS ---
        res_grs = rodar_n_vezes(grs, func, dom, modo,
                                n=N_RODADAS,
                                max_iter=MAX_ITER, paciencia=PACIENCIA)

        t1 = time.time()

        m_hc  = calcular_moda(res_hc,  casas=4)
        m_lrs = calcular_moda(res_lrs, casas=4)
        m_grs = calcular_moda(res_grs, casas=4)

        # Busca menor hiperparâmetro (somente se ótimo é conhecido)
        eps_min = sig_min = "N/A"
        if otimo is not None and abs(otimo) < 1e6:
            tol = max(0.5, abs(otimo) * 0.05 + 0.01)
            eps_min_val, _ = buscar_menor_epsilon(
                func, dom, modo, otimo, tol=tol, n_rodadas=20)
            sig_min_val, _ = buscar_menor_sigma(
                func, dom, modo, otimo, tol=tol, n_rodadas=20)
            eps_min = eps_min_val
            sig_min = sig_min_val
            hist_eps[pid]   = eps_min_val
            hist_sigma[pid] = sig_min_val

        print(f"  HC  (eps={eps}):  moda={m_hc:.6f}"
              f"  min={min(res_hc):.6f}  max={max(res_hc):.6f}")
        print(f"  LRS (sigma={sig}): moda={m_lrs:.6f}"
              f"  min={min(res_lrs):.6f}  max={max(res_lrs):.6f}")
        print(f"  GRS:          moda={m_grs:.6f}"
              f"  min={min(res_grs):.6f}  max={max(res_grs):.6f}")
        print(f"  Menor eps (HC): {eps_min}  |  Menor sigma (LRS): {sig_min}")
        print(f"  Tempo: {t1 - t0:.1f}s")

        linhas_tabela.append({
            "Função":         f"{pid} ({nome})",
            "Modo":           modo,
            "Ótimo Teórico":  otimo if otimo is not None else "--",
            "HC -- moda":      round(m_hc,  6),
            "LRS -- moda":     round(m_lrs, 6),
            "GRS -- moda":     round(m_grs, 6),
            "Menor eps (HC)":   eps_min,
            "Menor sigma (LRS)":  sig_min,
        })

        # Histograma das 100 rodadas
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        fig.suptitle(f"{pid} -- {nome} ({modo.upper()})", fontsize=12)
        for ax, res, label in zip(axes,
                                   [res_hc, res_lrs, res_grs],
                                   ["Hill Climbing", "LRS", "GRS"]):
            ax.hist(res, bins=20, color="steelblue", edgecolor="white", alpha=0.8)
            ax.set_title(label)
            ax.set_xlabel("f(x*)")
            ax.set_ylabel("Frequência")
        plt.tight_layout()
        plt.savefig(f"hist_{pid}.png", dpi=80)
        plt.close()

    # -------------------------------------------------------
    # TABELA FINAL
    # -------------------------------------------------------
    df = pd.DataFrame(linhas_tabela)
    print("\n" + "=" * 72)
    print("TABELA FINAL -- MODA DAS 100 RODADAS")
    print("=" * 72)
    print(df.to_string(index=False))

    df.to_csv("resultados_parte1.csv", index=False)
    print("\nArquivos gerados: resultados_parte1.csv  |  hist_F*.png")

    return df


if __name__ == "__main__":
    df = main()
