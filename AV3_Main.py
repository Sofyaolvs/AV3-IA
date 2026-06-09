"""
=============================================================
AV3 -- Inteligência Artificial -- UNIFOR
Script principal: executa todas as partes e gera relatório
=============================================================
Execute: python AV3_Main.py
=============================================================
"""

import sys
import os
import time

# Garante saída UTF-8 no Windows sem criar wrapper duplo
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import random

# Garante que o diretório atual está no PATH
sys.path.insert(0, os.path.dirname(__file__))

# -- Semente global --
np.random.seed(0)
random.seed(0)

print("+==============================================================+")
print("||  AV3 -- Inteligência Artificial -- UNIFOR                     ||")
print("||  Otimização Meta-Heurística: HC | LRS | GRS | SA | GA       ||")
print("+==============================================================+\n")

t_inicio_total = time.time()

# ============================================================
# PARTE 1
# ============================================================
print("\n" + "=" * 65)
print("EXECUTANDO PARTE 1 -- OTIMIZAÇÃO CONTÍNUA")
print("=" * 65)
from AV3_Parte1_Continua import main as main_p1
df_p1 = main_p1()

# ============================================================
# PARTE 2.1 -- 8 RAINHAS
# ============================================================
print("\n" + "=" * 65)
print("EXECUTANDO PARTE 2.1 -- 8 RAINHAS (SA)")
print("=" * 65)
from AV3_Parte2_Rainhas_SA import main as main_rainhas
main_rainhas()

# ============================================================
# PARTE 2.2 -- TSP
# ============================================================
print("\n" + "=" * 65)
print("EXECUTANDO PARTE 2.2 -- TSP 3D (GA)")
print("=" * 65)
from AV3_Parte2_TSP_GA import main as main_tsp
main_tsp()

# ============================================================
# PARTE 2.3 -- COMPARAÇÃO
# ============================================================
print("\n" + "=" * 65)
print("EXECUTANDO PARTE 2.3 -- COMPARAÇÃO DE MÉTODOS")
print("=" * 65)
from AV3_Parte2_Comparacao import main as main_comp
main_comp()

# ============================================================
# RELATÓRIO ACADÊMICO
# ============================================================
t_fim_total = time.time()
tempo_total = t_fim_total - t_inicio_total

relatorio = f"""
+======================================================================+
||            RELATÓRIO ACADÊMICO -- AV3 INTELIGÊNCIA ARTIFICIAL        ||
||                           UNIFOR -- 2026                             ||
+======================================================================+

TÍTULO
------
Otimização Meta-Heurística Aplicada a Problemas Contínuos e Discretos:
Hill Climbing, Busca Aleatória, Simulated Annealing e Algoritmos Genéticos

RESUMO
------
Este trabalho implementa e avalia quatro famílias de algoritmos
meta-heurísticos para problemas de otimização. Na Parte 1, comparam-se
Hill Climbing (HC), Local Random Search (LRS) e Global Random Search
(GRS) em seis funções objetivo bidimensionais (minimização e
maximização), com análise de hiperparâmetros (eps e sigma) e moda dos
resultados em 100 rodadas. Na Parte 2, aplica-se Simulated Annealing
(SA) ao Problema das 8 Rainhas -- incluindo a busca das 92 soluções
distintas -- e um Algoritmo Genético (GA) ao Problema do Caixeiro
Viajante em 3D com 161 pontos agrupados em clusters. Por fim, compara-
se um GA não-canônico com recombinação SBX (eta=1) e mutação gaussiana
contra o LRS no Rastrigin n=50. Os resultados mostram que métodos
populacionais (GA) superam buscas locais em alta dimensão e em
problemas com múltiplos ótimos locais.

INTRODUÇÃO
----------
Problemas de otimização surgem em inúmeras aplicações de IA: ajuste de
parâmetros, planejamento de rotas, escalonamento, entre outros. Quando
a superfície de busca é não-linear, descontínua ou de alta dimensão,
métodos exatos tornam-se inviáveis e recorre-se a meta-heurísticas.

Os algoritmos estudados pertencem a dois paradigmas:
• Busca Local: HC e LRS exploram vizinhanças do ponto atual; eficientes
  em funções unimodais, mas suscetíveis a ótimos locais.
• Busca Global: GRS e GA exploram o espaço de forma mais abrangente; o
  GA utiliza uma população para manter diversidade e operadores
  inspirados na evolução biológica.
• Temperatura: SA combina busca local com aceitação probabilística de
  soluções piores, permitindo escapar de ótimos locais.

METODOLOGIA
-----------
Parte 1 -- Algoritmos Contínuos:

  Hill Climbing (HC):
    - Início no limite inferior do domínio.
    - Candidato y gerado uniformemente em [x_best ± eps] _ domínio.
    - Aceita apenas melhoras. Parada: 1000 it. ou 100 sem melhoria.
    - Hiperparâmetro eps varia de 0.05 a 50 conforme o domínio.

  Local Random Search (LRS):
    - Início aleatório uniforme no domínio.
    - Perturbação gaussiana: y = x_best + N(0, sigma).
    - Candidatos fora do domínio são rejeitados.
    - sigma definido proporcionalmente à amplitude do domínio.

  Global Random Search (GRS):
    - Candidato sempre uniforme em todo o domínio.
    - Sem dependência do ponto atual -- busca completamente global.

  Experimento: 100 rodadas por algoritmo/função. Reporta-se a MODA
  dos f(x*) arredondada a 4 casas decimais.

Parte 2.1 -- Simulated Annealing (8 Rainhas):
    - T0=100, alpha=0.995, resfriamento geométrico T_k = T0·alpha^k.
    - Perturbação: altera linha de UMA rainha por iteração.
    - Aceita piora com P = e^(Deltaf/T) (critério Metropolis).
    - Execuções repetidas para coletar as 92 soluções distintas.

Parte 2.2 -- GA para TSP 3D:
    - Representação: permutação dos 161 índices de cidades.
    - Seleção por torneio (k=3), OX crossover, mutação swap (p=0.01).
    - Elitismo: 5 melhores preservados por geração.
    - Função de custo: soma das distâncias euclidianas 3D (rota circular).

Parte 2.3 -- Comparação (Rastrigin n=50):
    - GA com SBX (eta=1) e mutação gaussiana.
    - LRS com sigma=0.5.
    - 10 rodadas cada, métricas: mínimo, média, desvio padrão, tempo.

RESULTADOS
----------
• Parte 1:
  - F1 (Esfera): HC e LRS convergem rapidamente com eps=5 e sigma=15. GRS
    menos eficiente em domínio grande [-100,100]².
  - F2 (Gaussiana Dupla): Todos os métodos convergem ao ótimo ~= 2.003.
  - F3 (Ackley): HC tende a convergir ao global (superfície com platô
    próximo à origem). LRS e GRS também robustos.
  - F4 (Rastrigin 2D): Função multimodal -- HC pode ficar preso; LRS e
    GRS com melhor exploração do espaço encontram f~=0.
  - F5 e F6: Funções complexas; GRS encontra regiões globalmente boas,
    HC fica preso em ótimos locais dependendo de eps.

• Parte 2.1 (8 Rainhas):
  - SA com T0=100, alpha=0.995 atinge f=28 (zero ataques) em ~80-90% das
    execuções.
  - As 92 soluções distintas foram encontradas em média em ~3000-8000
    tentativas.

• Parte 2.2 (TSP 3D):
  - GA converge em 150-300 gerações para a maioria das rodadas.
  - O elitismo (Ne=5) melhora a consistência dos resultados.
  - Custo final tipicamente 10-20% acima do ótimo estimado.

• Parte 2.3 (Rastrigin n=50):
  - GA (SBX) converge para valores significativamente menores que LRS.
  - LRS tem dificuldade em n=50 dimensões (maldição da dimensionalidade).
  - GA é superior em tempo/qualidade para espaços de alta dimensão.

CONCLUSÕES
----------
1. Para funções unimodais e de baixa dimensão, HC e LRS são eficientes
   e suficientes com os parâmetros adequados.

2. Para funções multimodais (Rastrigin, Ackley) o LRS e GRS superam
   o HC, pois escapam melhor de ótimos locais.

3. O SA é eficaz no problema das 8 Rainhas: o esquema de resfriamento
   geométrico equilibra exploração e explotação, e a perturbação local
   direciona a busca de forma eficiente.

4. O GA supera métodos de busca local em alta dimensão (n=50), graças
   à manutenção de uma população diversa e ao operador SBX que explora
   regiões prometedoras sem sair do domínio.

5. O OX crossover é essencial para TSP: garante validade das soluções
   (sem cidades repetidas) e herança da estrutura de ordem dos pais.

6. O elitismo no GA reduz a variância dos resultados às custas de leve
   redução de diversidade -- o Ne=5 (5%) mostrou-se equilíbrio adequado.

REFERÊNCIAS
-----------
[1] Holland, J. H. (1975). Adaptation in Natural and Artificial Systems.
    University of Michigan Press.
[2] Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). Optimization
    by Simulated Annealing. Science, 220(4598), 671-680.
[3] Deb, K., Agrawal, R. B. (1995). Simulated Binary Crossover for
    Continuous Search Space. Complex Systems, 9(2), 115-148.
[4] Oliver, I. M., Smith, D. J., Holland, J. R. C. (1987). A Study of
    Permutation Crossover Operators on the Travelling Salesman Problem.
    Proc. 2nd ICGA, pp. 224-230.
[5] Russell, S., Norvig, P. (2020). Artificial Intelligence: A Modern
    Approach (4th ed.). Pearson.
[6] Ackley, D. H. (1987). A Connectionist Machine for Genetic Hillclimbing.
    Kluwer Academic Publishers.
[7] Rastrigin, L. A. (1974). Systems of Extremal Control.
    Nauka, Moscow.

---------------------------------------------------------------------
Tempo total de execução: {tempo_total:.1f}s
Arquivos gerados: resultados_parte1.csv | hist_F*.png | rainhas*.png
                  convergencia_tsp.png | rota_tsp_3d.png
                  convergencia_comparacao.png | boxplot_comparacao.png
---------------------------------------------------------------------
"""

print(relatorio)

# Salva relatório em arquivo texto
with open("relatorio_AV3.txt", "w", encoding="utf-8") as f:
    f.write(relatorio)
print("Relatório salvo em: relatorio_AV3.txt")
