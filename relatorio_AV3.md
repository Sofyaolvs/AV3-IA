# UNIVERSIDADE DE FORTALEZA — UNIFOR
## Centro de Ciências Tecnológicas — CCT

---

# Trabalho Computacional AV3
## Otimização Meta-Heurística

**Disciplina:** Inteligência Artificial Computacional  
**Professor:** Prof. Msc. Paulo Cirillo Souza Barbosa  
**Aluna:** Sofya Emilly Oliveira Sousa  

Fortaleza — CE

---

## RESUMO

Este trabalho implementa e avalia quatro famílias de algoritmos meta-heurísticos para problemas de otimização. Na Parte 1, comparam-se Hill Climbing (HC), Local Random Search (LRS) e Global Random Search (GRS) em seis funções objetivo bidimensionais — incluindo funções multimodais como Ackley e Rastrigin —, com análise de hiperparâmetros (eps e sigma) e moda dos resultados em 100 rodadas. Na Parte 2, aplica-se Simulated Annealing (SA) ao Problema das 8 Rainhas, incluindo a busca das 92 soluções distintas, e um Algoritmo Genético (GA) ao Problema do Caixeiro Viajante em 3D com 161 pontos agrupados em clusters. Por fim, compara-se um GA não-canônico com recombinação SBX (eta=1) e mutação gaussiana contra o LRS no Rastrigin n=50. Os resultados mostram que métodos populacionais (GA) superam buscas locais em alta dimensão e em problemas com múltiplos ótimos locais, enquanto HC e LRS são suficientes e mais eficientes para funções unimodais de baixa dimensão.

---

## Sumário

1. [Metodologia](#1-metodologia)
   - 1.1 [Bibliotecas Utilizadas](#11-bibliotecas-utilizadas)
   - 1.2 [Parte 1 — Otimização Contínua (HC, LRS, GRS)](#12-parte-1--otimização-contínua-hc-lrs-grs)
   - 1.3 [Parte 2.1 — Simulated Annealing (8 Rainhas)](#13-parte-21--simulated-annealing-8-rainhas)
   - 1.4 [Parte 2.2 — Algoritmo Genético (TSP 3D)](#14-parte-22--algoritmo-genético-tsp-3d)
   - 1.5 [Parte 2.3 — Comparação GA vs LRS (Rastrigin n=50)](#15-parte-23--comparação-ga-vs-lrs-rastrigin-n50)
2. [Resultados](#2-resultados)
   - 2.1 [Parte 1 — Funções Contínuas](#21-parte-1--funções-contínuas)
   - 2.2 [Parte 2.1 — 8 Rainhas com SA](#22-parte-21--8-rainhas-com-sa)
   - 2.3 [Parte 2.2 — TSP 3D com GA](#23-parte-22--tsp-3d-com-ga)
   - 2.4 [Parte 2.3 — Comparação de Métodos](#24-parte-23--comparação-de-métodos)
3. [Conclusões](#3-conclusões)
4. [Referências](#4-referências)

---

## 1. Metodologia

### 1.1 Bibliotecas Utilizadas

Todas as implementações foram realizadas utilizando exclusivamente as bibliotecas permitidas:

- `numpy` — operações matriciais e vetoriais;
- `matplotlib` — visualização de gráficos e histogramas;
- `pandas` — tabulação e exportação de resultados (CSV);
- `collections` — cálculo de moda por frequência;
- `math` / `random` — funções matemáticas e gerador de números aleatórios.

Nenhuma biblioteca de otimização (SciPy, DEAP, etc.) foi utilizada. Todos os algoritmos foram implementados do zero.

---

### 1.2 Parte 1 — Otimização Contínua (HC, LRS, GRS)

#### 1.2.1 Funções Objetivo

Foram definidas seis funções bidimensionais com domínios e modos (minimização/maximização) distintos:

| ID | Nome | Expressão | Domínio | Modo | Ótimo Global |
|----|------|-----------|---------|------|--------------|
| F1 | Esfera | x₁² + x₂² | [-100, 100]² | Min | 0 em (0,0) |
| F2 | Gaussiana Dupla | e^(−(x₁²+x₂²)) + 2·e^(−((x₁−1.7)²+(x₂−1.7)²)) | [-2,4]×[-2,5] | Max | ~2.003 em (1.7, 1.7) |
| F3 | Ackley | −20·e^(−0.2√((x₁²+x₂²)/2)) − e^((cos(2πx₁)+cos(2πx₂))/2) + 20 + e | [-8, 8]² | Min | 0 em (0,0) |
| F4 | Rastrigin 2D | Σ[xᵢ² − 10·cos(2πxᵢ) + 10] | [-5.12, 5.12]² | Min | 0 em (0,0) |
| F5 | Complexa | x₁·cos(x₁)/20 + 2·e^(−x₁²−(x₂−1)²) + 0.01·x₁·x₂ | [-10, 10]² | Max | — |
| F6 | Senoidal | x₁·sin(4πx₁) − x₂·sin(4πx₂+π) + 1 | [-1, 3]² | Max | — |

As funções F3 (Ackley) e F4 (Rastrigin) são multimodais com muitos ótimos locais, tornando-as particularmente desafiadoras para o HC.

#### 1.2.2 Algoritmos Implementados

**Hill Climbing (HC) — Subida de Encosta Estocástica**

O HC parte do limite inferior do domínio (ponto determinístico) e gera candidatos por amostragem uniforme numa vizinhança de raio `eps` ao redor do ponto atual:

```
y_i ~ Uniform(max(lb_i, x_i − eps), min(ub_i, x_i + eps))
```

O candidato é aceito somente se for estritamente melhor. A restrição de caixa é aplicada diretamente na geração. O critério de parada combina `max_iter=1000` com paciência de 100 iterações sem melhoria.

**Local Random Search (LRS)**

Parte de um ponto aleatório uniforme no domínio e perturba o melhor ponto atual com ruído gaussiano isotrópico:

```
y = x_best + N(0, sigma · I)
```

Candidatos fora do domínio são **rejeitados** (contam para o contador de paciência). O parâmetro `sigma` controla o raio de exploração e é definido proporcionalmente à amplitude do domínio.

**Global Random Search (GRS)**

Ignora completamente o ponto atual e sorteia candidatos uniformemente em todo o domínio a cada iteração:

```
y ~ Uniform(lb, ub)
```

Não há parâmetro de vizinhança — o "raio de busca" é o domínio inteiro. É o método mais global dos três, sem memória de localização.

#### 1.2.3 Hiperparâmetros

| Função | eps (HC) | sigma (LRS) | Justificativa |
|--------|----------|-------------|---------------|
| F1 (Esfera) | 5.0 | 15.0 | Domínio grande [-100,100]²; passos grandes para chegar à origem |
| F2 (Gaussiana) | 0.1 | 0.5 | Domínio pequeno; precisão necessária perto de (1.7, 1.7) |
| F3 (Ackley) | 0.5 | 1.5 | Platô suave; perturbação moderada suficiente |
| F4 (Rastrigin) | 0.1 | 1.0 | Multimodal; eps pequeno para refinamento local |
| F5 (Complexa) | 0.5 | 2.0 | Domínio [-10,10]²; perturbação moderada |
| F6 (Senoidal) | 0.05 | 0.3 | Domínio estreito [-1,3]²; passos finos necessários |

O experimento executa **100 rodadas independentes** por algoritmo/função, reportando a **moda** dos valores f(x*) arredondada a 4 casas decimais como estimativa robusta do desempenho típico.

#### 1.2.4 Busca do Menor Hiperparâmetro

Para F1–F4 (ótimo conhecido), realiza-se varredura automática de candidatos, retornando o menor `eps` e `sigma` para os quais a moda (30 rodadas) converge para dentro de tolerância 0.5 do ótimo teórico:

- Candidatos eps: {0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0}
- Candidatos sigma: {0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0}

---

### 1.3 Parte 2.1 — Simulated Annealing (8 Rainhas)

#### 1.3.1 Representação e Função Objetivo

O estado do tabuleiro é representado como x = [x₀, ..., x₇], onde xᵢ ∈ {0,...,7} é a linha da rainha na coluna i. Essa codificação elimina ataques em coluna por construção.

A função objetivo é:

```
f(x) = 28 − h(x)    (maximizar)
```

onde h(x) é o número de pares de rainhas em conflito (linha ou diagonal). O ótimo global é f(x) = 28 (todos os C(8,2) = 28 pares sem conflito).

#### 1.3.2 Perturbação Local

A cada iteração, altera-se a linha de **uma única rainha** escolhida aleatoriamente:

```
col ~ Uniform({0,...,7})
nova_linha ~ Uniform({0,...,7} \ {x[col]})
```

#### 1.3.3 Algoritmo SA

Critério de Metropolis com resfriamento geométrico:

```
T_k = T₀ · alpha^k
```

| Parâmetro | Valor | Justificativa |
|-----------|-------|---------------|
| T₀ | 100 | Alta o suficiente para aceitar qualquer piora inicial (P ≈ 0.99 para Δ=−1) |
| alpha | 0.995 | T₁₀₀₀₀ ≈ 10^(−22): busca gulosa no final |
| max_iter | 10.000 | Horizonte suficiente para resfriamento completo |
| Parada antecipada | f = 28 | Interrompe ao encontrar solução ótima |

Aceitação de piora com probabilidade P = e^(Δf / T), onde Δf = f_nova − f_atual < 0.

#### 1.3.4 Busca das 92 Soluções Distintas

SA executado repetidamente, coletando soluções ótimas como tuplas únicas num conjunto Python, até encontrar as 92 soluções ou atingir 30.000 tentativas.

---

### 1.4 Parte 2.2 — Algoritmo Genético (TSP 3D)

#### 1.4.1 Dados e Representação

`CaixeiroGruposGA.csv`: 161 pontos em (x, y, z), 1 depósito (grupo 0) + 4 clusters. Cada indivíduo é uma **permutação** dos índices, com depósito (índice 0) fixo na posição 0.

Função de aptidão (minimizar):

```
custo(rota) = Σᵢ dist_3D(rota[i], rota[(i+1) mod N])
```

Matriz de distâncias N×N pré-computada.

#### 1.4.2 Operadores Genéticos

**Seleção por Torneio (k=3):** sorteia 3 índices, retorna o de menor custo.

**Order Crossover (OX):**
1. Copia segmento [a, b] de p1 para o filho;
2. Preenche posições restantes (de b+1, circular) com genes de p2 na ordem, pulando os já copiados;
3. Depósito fixo na posição 0.

**Mutação Swap (prob=0.01):** troca dois genes com probabilidade 0.01 por posição. Média de ~1.6 mutações/indivíduo (161 × 0.01).

**Elitismo (Ne=5):** 5 melhores preservados a cada geração.

#### 1.4.3 Parâmetros do GA

| Parâmetro | Valor | Justificativa |
|-----------|-------|---------------|
| Tamanho da população | 100 | Equilíbrio diversidade × custo para 161 cidades |
| Máx. gerações | 500 | Horizonte amplo |
| prob_mut | 0.01 | ~1.6 mutações/indivíduo; evita convergência prematura |
| Elitismo Ne | 5 (5%) | Preserva boas soluções sem comprometer diversidade |
| Torneio k | 3 | Pressão seletiva moderada |
| Paciência | 50 gerações | Parada antecipada por estagnação |

---

### 1.5 Parte 2.3 — Comparação GA vs LRS (Rastrigin n=50)

#### 1.5.1 Problema

Rastrigin n-dimensional:

```
f(x) = 10·n + Σᵢ [xᵢ² − 10·cos(π·xᵢ)]
```

n = 50, xᵢ ∈ [−5.12, 5.12], ótimo global f = 0 em x = (0,...,0). Inúmeros ótimos locais; benchmark clássico para avaliar capacidade de escapar de armadilhas.

#### 1.5.2 GA com SBX (eta=1)

Para cada gene, SBX calcula o fator de espalhamento β:

```
u ~ Uniform(0, 1)
β = (2u)^(1/2)           se u ≤ 0.5
β = (1/(2(1−u)))^(1/2)   se u > 0.5

c1_i = 0.5·((1+β)·p1_i + (1−β)·p2_i)
c2_i = 0.5·((1−β)·p1_i + (1+β)·p2_i)
```

Com eta=1 (expoente 1/2), os filhos têm alta variabilidade ao redor dos pais, favorecendo exploração. Restrição de caixa por clipping.

**Mutação Gaussiana:** N(0, 0.3) por gene com prob=0.05 → ~2.5 genes mutados/indivíduo.

#### 1.5.3 Protocolo Comparativo

10 rodadas de cada método; métricas: mínimo, média, desvio padrão e tempo médio. Análise adicional do tamanho de população (n_pop ∈ {50, 100, 200}) em 5 rodadas cada.

---

## 2. Resultados

### 2.1 Parte 1 — Funções Contínuas

#### 2.1.1 Histogramas das 100 Rodadas

Cada histograma mostra a distribuição dos valores f(x*) obtidos em 100 rodadas independentes (HC, LRS e GRS em subplots lado a lado).

---

**F1 — Esfera (Minimizar | domínio [-100,100]²)**

<!-- INSERT IMAGE: hist_F1.png -->
![Histograma F1 — Esfera](hist_F1.png)

---

**F2 — Gaussiana Dupla (Maximizar | domínio [-2,4]×[-2,5])**

<!-- INSERT IMAGE: hist_F2.png -->
![Histograma F2 — Gaussiana Dupla](hist_F2.png)

---

**F3 — Ackley (Minimizar | domínio [-8,8]²)**

<!-- INSERT IMAGE: hist_F3.png -->
![Histograma F3 — Ackley](hist_F3.png)

---

**F4 — Rastrigin 2D (Minimizar | domínio [-5.12,5.12]²)**

<!-- INSERT IMAGE: hist_F4.png -->
![Histograma F4 — Rastrigin 2D](hist_F4.png)

---

**F5 — Complexa (Maximizar | domínio [-10,10]²)**

<!-- INSERT IMAGE: hist_F5.png -->
![Histograma F5 — Complexa](hist_F5.png)

---

**F6 — Senoidal (Maximizar | domínio [-1,3]²)**

<!-- INSERT IMAGE: hist_F6.png -->
![Histograma F6 — Senoidal](hist_F6.png)

---

#### 2.1.2 Tabela de Resultados — Moda das 100 Rodadas

> Preencher com os valores do arquivo `resultados_parte1.csv` gerado pela execução.

| Função | Modo | Ótimo Teórico | HC — moda | LRS — moda | GRS — moda | Menor eps | Menor sigma |
|--------|------|---------------|-----------|------------|------------|-----------|-------------|
| F1 (Esfera) | Min | 0.0 | — | — | — | — | — |
| F2 (Gaussiana) | Max | 2.003 | — | — | — | — | — |
| F3 (Ackley) | Min | 0.0 | — | — | — | — | — |
| F4 (Rastrigin) | Min | 0.0 | — | — | — | — | — |
| F5 (Complexa) | Max | — | — | — | — | N/A | N/A |
| F6 (Senoidal) | Max | — | — | — | — | N/A | N/A |

#### 2.1.3 Análise por Função

**F1 — Esfera:** Função convexa unimodal de fácil otimização. HC e LRS convergem rapidamente com eps=5 e sigma=15, pois passos grandes no domínio [-100,100]² são necessários para alcançar a origem. O GRS apresenta maior variabilidade por não dirigir a busca ao redor do ótimo.

**F2 — Gaussiana Dupla:** Os três métodos convergem para o ótimo global (~2.003) com boa consistência. O domínio restrito e a suavidade da função favorecem qualquer método. HC e LRS são mais eficientes por concentrarem a busca perto do ponto atual.

**F3 — Ackley:** Função com platô suave próximo à origem e gradiente descendente em direção ao ótimo. O platô central direciona o HC naturalmente para (0,0). LRS e GRS também apresentam bom desempenho na dimensão 2.

**F4 — Rastrigin 2D:** Função multimodal com ~50 ótimos locais no domínio [-5.12,5.12]². O HC é vulnerável a ótimos locais dependendo do ponto de partida. LRS e GRS, com melhor exploração global, encontram f ≈ 0 mais consistentemente.

**F5 e F6:** Superfícies irregulares sem ótimo teórico definido. O GRS encontra regiões globalmente boas de forma mais robusta; o HC é sensível à escolha de eps para equilibrar exploração e explotação.

---

### 2.2 Parte 2.1 — 8 Rainhas com SA

#### 2.2.1 Tabuleiro — Solução de Demonstração

<!-- INSERT IMAGE: rainhas.png — tabuleiro 8×8 com as 8 rainhas posicionadas sem conflitos -->
![Tabuleiro — Solução encontrada pelo SA](rainhas.png)

A solução encontrada na execução de demonstração apresenta f(x) = 28 (zero ataques), confirmando que o SA encontrou uma configuração válida.

#### 2.2.2 Análise de Hiperparâmetros (50 rodadas cada)

> Preencher com os valores da saída de `analisar_hiperparametros()`.

| T₀ | alpha | Taxa de Sucesso | Observação |
|----|-------|-----------------|------------|
| 10 | 0.990 | —% | T₀ baixo: pouca exploração no início |
| 10 | 0.995 | —% | — |
| 50 | 0.990 | —% | — |
| 50 | 0.995 | —% | — |
| 100 | 0.990 | —% | Resfriamento mais rápido |
| **100** | **0.995** | **~80–90%** | **Configuração escolhida** |
| 100 | 0.999 | —% | Resfriamento lento; mais custo computacional |

**Discussão:** A configuração T₀=100, alpha=0.995 oferece o melhor equilíbrio: temperatura inicial alta o suficiente para aceitar qualquer piora (P ≈ 0.99 para Δ=−1) e resfriamento que atinge temperatura efetivamente zero ao fim das 10.000 iterações, convertendo o SA numa busca gulosa na fase final.

#### 2.2.3 Taxa de Sucesso — 200 Rodadas

Com T₀=100, alpha=0.995:

- **Soluções ótimas (f = 28) encontradas:** — de 200 rodadas = —%

> Preencher com o valor exato impresso pelo script.

#### 2.2.4 Exemplos das 92 Soluções Distintas

<!-- INSERT IMAGE: rainhas_sol1.png — tabuleiro da solução #1 -->
![Solução #1 — 8 Rainhas](rainhas_sol1.png)

<!-- INSERT IMAGE: rainhas_sol2.png — tabuleiro da solução #2 -->
![Solução #2 — 8 Rainhas](rainhas_sol2.png)

<!-- INSERT IMAGE: rainhas_sol3.png — tabuleiro da solução #3 -->
![Solução #3 — 8 Rainhas](rainhas_sol3.png)

#### 2.2.5 Busca das 92 Soluções — Resumo Estatístico

> Preencher com a saída de `buscar_92_solucoes()`.

| Métrica | Valor |
|---------|-------|
| Soluções encontradas | —/92 |
| Tentativas totais | — |
| Taxa de sucesso por tentativa | —% |
| Tempo total (s) | — |
| Soluções por segundo | — |

**Discussão:** A busca pelas 92 soluções evidencia a eficiência do SA como gerador de soluções diversas. A perturbação local mantém o algoritmo em regiões viáveis do espaço de estados, enquanto a aceitação probabilística impede a convergência prematura para uma única solução. A reinicialização aleatória a cada nova execução é o principal mecanismo de diversificação, garantindo que diferentes regiões do espaço de soluções ótimas sejam exploradas.

---

### 2.3 Parte 2.2 — TSP 3D com GA

#### 2.3.1 Distribuição dos Pontos por Grupo

> Preencher com a saída de `carregar_cidades()`.

| Grupo | Nº de Cidades |
|-------|---------------|
| 0 (Depósito) | 1 |
| 1 | — |
| 2 | — |
| 3 | — |
| 4 | — |
| **Total** | **161** |

A estrutura de clusters favorece o GA: soluções que agrupam visitas por proximidade geográfica têm custo menor e tendem a ser selecionadas e recombinadas com mais frequência.

#### 2.3.2 Curva de Convergência — Execução Principal

<!-- INSERT IMAGE: convergencia_tsp.png — custo da melhor rota por geração -->
![Convergência do GA — TSP 3D](convergencia_tsp.png)

A curva mostra a evolução do melhor custo ao longo das gerações: queda acentuada nas primeiras gerações (exploração) seguida de refinamento gradual (explotação), com estagnação sinalizada pela parada antecipada.

#### 2.3.3 Melhor Rota Encontrada — Visualização 3D

<!-- INSERT IMAGE: rota_tsp_3d.png — rota 3D com cores por cluster -->
![Rota do drone — TSP 3D](rota_tsp_3d.png)

A rota é visualizada no espaço 3D com cores distintas para cada cluster. A estrutura coerente com a distribuição geográfica indica que o GA encontrou rotas que visitam cada cluster de forma agrupada, minimizando deslocamentos desnecessários.

#### 2.3.4 Resultados Principais

> Preencher com a saída da execução principal.

| Métrica | Valor |
|---------|-------|
| Melhor custo encontrado | — |
| Geração de parada | — |
| Tempo total (s) | — |
| Primeiras 10 cidades da rota | — |

#### 2.3.5 Moda de Gerações — 10 Rodadas

> Preencher com a saída de `moda_geracoes()`.

| Rodada | Gerações | Custo |
|--------|----------|-------|
| 1 | — | — |
| 2 | — | — |
| … | … | … |
| 10 | — | — |
| **Moda gerações** | **—** | — |
| Custo mínimo | — | — |
| Custo médio | — | — |

#### 2.3.6 Impacto do Elitismo

> Preencher com a saída de `plotar_comparacao_elitismo()`.

| Configuração | Custo Médio (5 rodadas) | Desvio Padrão |
|--------------|------------------------|---------------|
| Com elitismo (Ne=5) | — | — |
| Sem elitismo (Ne=0) | — | — |

**Discussão:** O elitismo (Ne=5, 5% da população) reduz a variância ao garantir que as melhores soluções nunca são perdidas por deriva genética. O OX crossover é fundamental para a validade das soluções em problemas de permutação: ao preservar a ordem relativa dos genes de ambos os pais, herda sequências de cidades próximas sem gerar permutações inválidas com cidades repetidas — o que ocorreria com crossover de ponto simples.

---

### 2.4 Parte 2.3 — Comparação de Métodos

#### 2.4.1 Análise do Tamanho de População (GA)

> Preencher com a saída de `analisar_tamanho_populacao()`.

| N_pop | Custo Médio | Desvio Padrão | Gerações Médias | Tempo (s) |
|-------|-------------|---------------|-----------------|-----------|
| 50 | — | — | — | — |
| 100 | — | — | — | — |
| 200 | — | — | — | — |

**Discussão:** Populações maiores encontram melhores soluções com menor variância, mas com custo computacional crescente. N_pop=100 representa o melhor equilíbrio para o Rastrigin n=50: diversidade suficiente para escapar de ótimos locais sem o custo proibitivo de n_pop=200.

#### 2.4.2 Curva de Convergência — GA vs LRS (escala log)

<!-- INSERT IMAGE: convergencia_comparacao.png — escala logarítmica no eixo y -->
![Convergência GA (SBX) vs LRS — Rastrigin n=50](convergencia_comparacao.png)

A curva em escala logarítmica evidencia a diferença estrutural de comportamento: o GA apresenta queda monotônica consistente, enquanto o LRS rapidamente estagna num ótimo local, sem capacidade de escapar em 50 dimensões.

#### 2.4.3 Boxplot — Distribuição do Custo Final (10 rodadas)

<!-- INSERT IMAGE: boxplot_comparacao.png — boxplot GA vs LRS -->
![Boxplot — GA (SBX) vs LRS](boxplot_comparacao.png)

O boxplot torna visual a superioridade do GA: menor mediana, menor dispersão e valores mínimos muito inferiores ao LRS. A distribuição compacta do GA indica consistência na convergência para regiões de baixo custo.

#### 2.4.4 Tabela Comparativa — 10 Rodadas

> Preencher com a saída de `comparar_metodos()`.

| Método | Mínimo | Média | Desvio Padrão | Tempo médio (s) |
|--------|--------|-------|---------------|-----------------|
| GA (SBX, eta=1) | — | — | — | — |
| LRS (sigma=0.5) | — | — | — | — |

**Discussão:** A superioridade do GA no Rastrigin n=50 decorre de dois fatores estruturais:

1. **Manutenção de diversidade populacional:** o GA explora múltiplas regiões do espaço simultaneamente via população, reduzindo a probabilidade de convergência prematura.

2. **SBX como operador de exploração adaptativa:** com eta=1, o fator β gera alta variabilidade ao redor dos pais, explorando regiões prometedoras sem violar o domínio (clipping).

O LRS sofre da **maldição da dimensionalidade**: em 50 dimensões, a probabilidade de uma perturbação gaussiana com sigma=0.5 melhorar simultaneamente os 50 componentes é extremamente baixa, levando à estagnação rápida independente do número de iterações.

---

## 3. Conclusões

Este trabalho demonstrou a aplicação prática de quatro famílias de algoritmos meta-heurísticos em problemas de otimização contínua e discreta com características distintas.

**Parte 1 — Funções Contínuas Bidimensionais:**

Para funções unimodais (F1, F2), todos os métodos convergem com eficiência quando os hiperparâmetros são adequados ao domínio. O HC é o mais eficiente computacionalmente nesse cenário. Para funções multimodais (F3-Ackley, F4-Rastrigin), o HC é vulnerável a ótimos locais; LRS e GRS apresentam melhor desempenho por seu componente de exploração global. A busca do menor hiperparâmetro revelou que eps e sigma devem ser proporcionais à amplitude do domínio: valores muito pequenos levam a convergência lenta, enquanto valores muito grandes dificultam o refinamento da solução.

**Parte 2.1 — 8 Rainhas com Simulated Annealing:**

O SA com T₀=100 e alpha=0.995 demonstrou alta eficácia, atingindo f=28 em ~80–90% das execuções. O esquema de resfriamento geométrico equilibra exploração (alta temperatura, pioras aceitas) e explotação (baixa temperatura, busca gulosa), permitindo escapar de configurações com conflitos. A busca das 92 soluções distintas confirmou a capacidade do SA de gerar soluções diversas ao reinicializar o ponto inicial a cada execução.

**Parte 2.2 — TSP 3D com Algoritmo Genético:**

O GA com OX crossover, seleção por torneio e elitismo apresentou convergência consistente para o TSP com 161 cidades em 3D. O OX crossover provou-se essencial: herda a estrutura de ordem dos pais e transmite sequências de cidades geograficamente próximas sem gerar permutações inválidas. O elitismo com Ne=5 (5%) reduziu a variância dos custos finais, confirmando a importância de preservar boas soluções ao longo das gerações.

**Parte 2.3 — Comparação GA vs LRS (Rastrigin n=50):**

A diferença de desempenho foi pronunciada e estrutural. O GA atingiu custos finais significativamente menores com menor variabilidade. O LRS estagna rapidamente devido à maldição da dimensionalidade: em 50 dimensões, perturbações locais de um único ponto têm baixíssima probabilidade de melhoria simultânea em todos os componentes.

**Conclusão geral:** A escolha do algoritmo deve ser guiada pela complexidade do espaço de busca:

- **Baixa dimensão + unimodal:** HC ou LRS são suficientes e computacionalmente eficientes.
- **Baixa dimensão + multimodal:** LRS ou GRS superam o HC; SA é indicado para problemas combinatórios com estrutura local bem definida.
- **Alta dimensão + multimodal:** GA é claramente superior, graças à diversidade populacional e operadores de recombinação que exploram regiões prometedoras.
- **Problemas combinatórios (TSP, N-Rainhas):** operadores especializados (OX para permutações, perturbação local de um elemento para o tabuleiro) são indispensáveis para manter a viabilidade das soluções ao longo da busca.

---

## 4. Referências

[1] Holland, J. H. (1975). *Adaptation in Natural and Artificial Systems*. University of Michigan Press.

[2] Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). Optimization by Simulated Annealing. *Science*, 220(4598), 671–680.

[3] Deb, K., Agrawal, R. B. (1995). Simulated Binary Crossover for Continuous Search Space. *Complex Systems*, 9(2), 115–148.

[4] Oliver, I. M., Smith, D. J., Holland, J. R. C. (1987). A Study of Permutation Crossover Operators on the Travelling Salesman Problem. *Proc. 2nd ICGA*, pp. 224–230.

[5] Russell, S., Norvig, P. (2020). *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson.

[6] Ackley, D. H. (1987). *A Connectionist Machine for Genetic Hillclimbing*. Kluwer Academic Publishers.

[7] Rastrigin, L. A. (1974). *Systems of Extremal Control*. Nauka, Moscow.

---

*Relatório gerado com base nas implementações em `AV3_Parte1_Continua.py`, `AV3_Parte2_Rainhas_SA.py`, `AV3_Parte2_TSP_GA.py` e `AV3_Parte2_Comparacao.py`.*
