# Comparativo: dados antigos x dados atuais do projeto de PDI

Este arquivo é gerado por `python -m src.comparar_versoes`.

## O que mudou nos dados

O projeto de PDI ([github.com/JoaoLuisVignoli/Projeto_PDI](https://github.com/JoaoLuisVignoli/Projeto_PDI)) mudou o treino da SVM no commit `f0b29f7` (30/11/2026):

- **Antes** (commit `2da66eb`, 28/11): a SVM fazia *undersampling* e treinava com só 355 imagens (71 por classe, o tamanho da menor classe, Basophil).
- **Depois** (commit `f0b29f7`): a SVM treina com todas as 3491 imagens de treino e usa pesos por classe. O conjunto de teste continua o mesmo (as mesmas 650 fotos e 848 células).

No mesmo commit, os CSVs de descritores foram gerados de novo, com o mesmo `gerar_descritores.py`. Cerca de 27% das células têm diferenças pequenas nos atributos (sobretudo nas medidas do citoplasma), provavelmente por diferenças de versão de bibliotecas ou pela aleatoriedade do k-means.

Foram atualizados em `data/`:

- `svm_previsoes_kmeans.csv` e `svm_previsoes_otsu.csv`: previsões da SVM nova;
- `descritores_kmeans.csv` e `descritores_otsu.csv`: descritores regenerados.

Os resultados com os dados antigos ficam em `resultados/versao_anterior_pdi/`. O código do experimento e a divisão dos dados são os mesmos nas duas execuções (treino 2618, validação 873, teste 848).

## Resultados no teste

### k-means

| Modelo | F1 macro antes | F1 macro depois | Diferença | Acurácia antes | Acurácia depois | Diferença |
| --- | --- | --- | --- | --- | --- | --- |
| Árvore | 0,894 | 0,891 | -0,003 | 0,934 | 0,936 | +0,002 |
| A* | 0,779 | 0,769 | -0,010 | 0,891 | 0,888 | -0,003 |
| Fusão | 0,894 | 0,892 | -0,001 | 0,939 | 0,938 | -0,001 |
| k-NN | 0,928 | 0,927 | -0,001 | 0,959 | 0,956 | -0,002 |
| GaussianNB | 0,811 | 0,817 | +0,007 | 0,855 | 0,856 | +0,001 |
| **SVM (PDI)** | 0,889 | 0,953 | +0,064 | 0,929 | 0,975 | +0,046 |

Parâmetros escolhidos na validação e tamanho dos conjuntos de regras:

| | Antes | Depois |
| --- | --- | --- |
| Profundidade da árvore | 6 | 6 |
| A\* (p_min, c_min, prof) | (0.9, 10, 3) | (0.9, 10, 3) |
| k-NN (k, distância) | 3, manhattan | 3, manhattan |
| Árvore: regras / condições | 40 / 222 | 40 / 222 |
| A*: regras / condições | 55 / 103 | 53 / 99 |
| Fusão: regras / condições | 27 / 104 | 27 / 100 |
| Fusão: teste sem regra (vai para a classe padrão) | 36,8% | 34,7% |

### Otsu

| Modelo | F1 macro antes | F1 macro depois | Diferença | Acurácia antes | Acurácia depois | Diferença |
| --- | --- | --- | --- | --- | --- | --- |
| Árvore | 0,854 | 0,850 | -0,005 | 0,914 | 0,912 | -0,002 |
| A* | 0,807 | 0,810 | +0,003 | 0,895 | 0,895 | 0 |
| Fusão | 0,862 | 0,861 | -0,001 | 0,919 | 0,917 | -0,001 |
| k-NN | 0,900 | 0,893 | -0,007 | 0,943 | 0,947 | +0,003 |
| GaussianNB | 0,743 | 0,743 | 0 | 0,750 | 0,750 | 0 |
| **SVM (PDI)** | 0,876 | 0,951 | +0,075 | 0,914 | 0,971 | +0,057 |

Parâmetros escolhidos na validação e tamanho dos conjuntos de regras:

| | Antes | Depois |
| --- | --- | --- |
| Profundidade da árvore | 8 | 8 |
| A\* (p_min, c_min, prof) | (0.8, 5, 3) | (0.8, 5, 3) |
| k-NN (k, distância) | 3, euclidean | 7, manhattan |
| Árvore: regras / condições | 86 / 593 | 85 / 581 |
| A*: regras / condições | 79 / 142 | 84 / 152 |
| Fusão: regras / condições | 34 / 162 | 34 / 167 |
| Fusão: teste sem regra (vai para a classe padrão) | 35,4% | 35,7% |

## Conclusão

- **Modelos do trabalho de IA:** a troca dos descritores mudou pouco os resultados. A maior diferença no teste, em F1 macro ou acurácia, foi de 0,010. Mudanças pequenas nos atributos alteram alguns limiares e, com isso, o número de regras, mas não o desempenho de forma relevante.
- **SVM do PDI:** subiu de F1 macro 0,889 para 0,953 (acurácia 0,929 → 0,975, k-means). A melhora vem da remoção do *undersampling*, não dos descritores. Com os descritores novos e o código antigo, a SVM continua em cerca de 0,89.
- **Efeito na comparação:** antes, a SVM ficava abaixo do k-NN e empatava com a fusão. Agora ela é o melhor modelo da tabela, à frente do melhor modelo do trabalho (k-NN, F1 macro 0,927).
- A SVM treina com treino + validação (3491 células, com validação cruzada interna para C e gamma). Os modelos deste trabalho treinam só com o treino (2618) e usam a validação para escolher parâmetros. Parte da vantagem da SVM pode vir dessa diferença.
