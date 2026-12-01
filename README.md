# Spaceship Titanic: previsão de passageiros transportados

Trabalho final de Machine Learning (CCC299, UPF, 2026.2): Lucian Belini, Erik Ferreira da Rocha e João Gabriel Kobielski.

O desafio do Kaggle [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic) é uma classificação binária: prever se cada passageiro foi transportado para outra dimensão (`Transported`). A métrica é a acurácia. Comparamos três técnicas, **Regressão Logística**, **Random Forest** e **SVM com kernel RBF**, contra uma referência que sempre prevê a classe majoritária.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `spaceship_titanic.ipynb` | Notebook completo: 1. Análise exploratória, 2. Pré-processamento, 3. Modelos, 4. Comparação, 5. Submissões |
| `submissions/` | Arquivos enviados ao Kaggle: `logreg.csv`, `random_forest.csv`, `svm_rbf.csv` |
| `resultados/` | Tabelas em CSV: resultados, busca de hiperparâmetros, `classification_report`, acurácia por segmento e importância dos atributos |
| `figuras/` | Gráficos em PNG usados no relatório |
| `requirements.txt` | Versões das bibliotecas usadas |

Os dados do Kaggle (`spaceship-titanic.zip`) não fazem parte do repositório, porque as regras da competição não permitem redistribuí-los. Baixe o ZIP na aba *Data* da competição.

## Como executar

**No Google Colab:** abra o notebook, rode a primeira célula, envie o `spaceship-titanic.zip` quando ela pedir e depois rode todas as células em ordem.

**Localmente** (Windows, a partir da pasta do projeto, com o `spaceship-titanic.zip` nela):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute spaceship_titanic.ipynb --output executado.ipynb
```

No Linux ou macOS, use `python3 -m venv .venv` e `.venv/bin/` no lugar de `.\.venv\Scripts\`. A execução completa leva de 1 a 3 minutos, quase todos na busca de hiperparâmetros. Ela recria as pastas `resultados/`, `figuras/` e `submissions/`.

## Método

- **Pré-processamento:** atributos derivados do grupo de viagem (`GroupSize`), da cabine (`Deck`, `CabinNum`, `Side`) e dos gastos (`TotalSpend`, `ZeroSpend`). Os gastos ausentes de passageiros em sono criogênico viram 0. Os demais ausentes são imputados pela mediana ou pela moda dentro do `Pipeline`, e as categóricas passam por one-hot. A Regressão Logística e a SVM recebem também log1p nos gastos e padronização.
- **Validação:** `StratifiedGroupKFold` com 5 divisões, agrupado pelo grupo de viagem, porque nenhum grupo do treino aparece no teste. As mesmas divisões servem à busca de hiperparâmetros (`GridSearchCV`) e à avaliação final (`cross_validate`).
- **Submissões:** cada técnica é retreinada com todo o `train.csv` usando os hiperparâmetros escolhidos.

## Resultados

Acurácia média nas 5 divisões de validação (semente 42):

| Modelo | Hiperparâmetros | Treino | Validação | Kaggle (pública) |
|---|---|---|---|---|
| Referência (Dummy) | — | 50,41% | 49,45% ± 1,03 | — |
| Regressão Logística | C=0,1 | 77,71% | 77,57% ± 1,45 | 0,78045 |
| Random Forest | max_depth=None, min_samples_leaf=5 | 87,86% | 80,80% ± 1,57 | 0,79635 |
| SVM RBF | C=1, gamma=scale | 81,75% | 80,25% ± 1,87 | **0,79728** |

A tabela completa, com o tempo de treino, fica em `resultados/resultados.csv`. O tempo muda conforme a máquina; os demais números se repetem a cada execução.

No Kaggle, as três notas ficaram dentro de um desvio padrão da validação, o que indica que a validação por grupo estimou bem o desempenho em dados novos. A SVM teve a melhor nota pública e superou a Random Forest por pouco, que tinha liderado a validação. A diferença entre as duas (0,09 ponto) é bem menor que o desvio padrão. A Random Forest foi a que mais caiu (cerca de 1,2 ponto), o que combina com a maior distância entre treino e validação.

**Limitação:** a busca de hiperparâmetros e a avaliação final usam as mesmas divisões, então a acurácia de validação tende a sair um pouco otimista. A pontuação pública do Kaggle serve como conferência independente.
