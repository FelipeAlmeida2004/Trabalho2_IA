# Trabalho2_IA

Agente com aprendizado supervisionado para classificação de leucócitos (neutrófilo, eosinófilo, basófilo, linfócito e monócito) por regras geradas automaticamente. Trabalho 2 da disciplina de Inteligência Artificial (UFSCar, 2026/2).

As dependências do projeto são gerenciadas com o [Poetry](https://python-poetry.org/docs/).

## Sobre o projeto

O agente classifica cada célula a partir de atributos extraídos da imagem (forma, cor e textura) por técnicas de processamento digital de imagens. Nenhuma regra é escrita à mão: elas são geradas por dois algoritmos com vieses de busca diferentes e depois fundidas num único conjunto.

1. **Percepção (PDI):** cada imagem de célula vira uma linha com 89 atributos (9 de forma, 44 de cor e 36 de textura, medidos no núcleo e no citoplasma). Os rótulos (classes) vêm do dataset.
2. **Gerador 1: árvore de decisão.** Implementada do zero com o índice de Gini. Cada caminho da raiz até uma folha vira uma regra.
3. **Gerador 2: cobertura sequencial com A\*.** Para cada classe, o A\* encontra a regra com menos condições que atinge uma precisão e uma cobertura mínimas; a cobertura sequencial remove as células cobertas e repete até cobrir a classe.
4. **Fusão das regras:** regras iguais (mesma classe e cobrem exatamente as mesmas células de treino) entram no conjunto final; as exclusivas de cada gerador entram por **subida de encosta**, uma por vez, enquanto melhorarem o F1 macro na validação.
5. **Decisão:** se mais de uma regra cobre a célula e elas discordam, vence a de maior confiança (precisão no treino). Se nenhuma regra cobre a célula, ela recebe a classe mais frequente no treino (neutrófilo).
6. **Comparação:** o conjunto final é comparado, no mesmo conjunto de teste, com k-NN e GaussianNB (scikit-learn) e com a SVM do projeto de PDI.

Os dois geradores e a fusão usam os mesmos **limiares candidatos**: 16 quantis por atributo, calculados só no treino (1044 limiares no total). Sem isso, seriam cerca de 72 mil limiares e o A\* não terminaria em tempo viável.

### Situação atual

| Etapa | Situação |
| --- | --- |
| Árvore de decisão (Gini), previsão e extração de regras | Concluída e validada com o scikit-learn (Iris: mesmas previsões, 6 erros em 150) |
| Simplificação das regras | Concluída |
| Gerador 2: A\* e cobertura sequencial | Concluído, com limite de expansões (`max_exp`) |
| Fusão das regras | Concluída e testada com os casos de teste |
| Extração de atributos (PDI) | Concluída no projeto de PDI; CSVs copiados para `data/` |
| Divisão treino/validação/teste por foto | Concluída |
| Experimento completo e comparação | Concluído (`src/experimento.py`) |

## Dados

- **Dataset:** Raabin-WBC, conjunto Test-A: 4339 imagens, uma célula por imagem. Neutrophil 2660, Lymphocyte 1034, Eosinophil 322, Monocyte 234, Basophil 89.
- **Atributos:** gerados pelo projeto de PDI ([github.com/JoaoLuisVignoli/Projeto_PDI](https://github.com/JoaoLuisVignoli/Projeto_PDI), script `gerar_descritores.py`; versão de 30/11/2026, commit `f0b29f7`). Há duas versões, que diferem na separação do núcleo: `descritores_kmeans.csv` (k-means em Lab dentro da célula) e `descritores_otsu.csv`. O experimento principal usa o k-means.
- **Divisão:** treino 60% / validação 20% / teste 20%, **por foto**. Algumas fotos têm várias células (arquivos `..._0.jpg`, `..._1.jpg`), e células da mesma foto nunca ficam em partes diferentes. O teste é exatamente o mesmo usado pela SVM do projeto de PDI; o restante é dividido com `StratifiedGroupKFold`.

| Parte | Células | Basophil | Eosinophil | Lymphocyte | Monocyte | Neutrophil |
| --- | --- | --- | --- | --- | --- | --- |
| Treino | 2618 | 53 | 195 | 621 | 140 | 1609 |
| Validação | 873 | 18 | 65 | 207 | 47 | 536 |
| Teste | 848 | 18 | 62 | 206 | 47 | 515 |

A pasta `pdi/` (clone local do projeto de PDI) é ignorada pelo git. Só os CSVs necessários ficam em `data/`.

## Resultados

Teste com `descritores_kmeans.csv`. Os parâmetros de cada modelo foram escolhidos pelo F1 macro na validação: árvore com profundidade 6; A\* com `p_min=0.9`, `c_min=10`, profundidade 3 e `max_exp=200`; k-NN com k=3 e distância Manhattan.

| Modelo | F1 macro | Acurácia | Regras | Condições |
| --- | --- | --- | --- | --- |
| Árvore | 0,891 | 0,936 | 40 | 222 |
| A\* | 0,769 | 0,888 | 53 | 99 |
| **Fusão** | **0,892** | **0,938** | **27** | **100** |
| k-NN | 0,927 | 0,956 | – | – |
| GaussianNB | 0,817 | 0,856 | – | – |
| SVM (projeto de PDI) | 0,953 | 0,975 | – | – |

- A fusão tem praticamente o mesmo F1 da árvore com menos da metade das condições (100 contra 222); 13 regras finais vêm da árvore e 14 do A\*.
- A SVM do projeto de PDI é o melhor modelo da tabela. Ela treina com treino + validação (3491 células, com validação cruzada interna para escolher C e gamma), enquanto os modelos deste trabalho treinam com 2618 células e usam a validação para escolher parâmetros. Parte da vantagem pode vir dessa diferença.
- Não houve regras comuns entre os dois geradores. Todo o conjunto final veio da subida de encosta.
- 34,7% das células de teste não são cobertas por nenhuma regra da fusão e recebem a classe padrão (neutrófilo). Na prática, a subida de encosta deixou os neutrófilos para o "senão".
- Com `descritores_otsu.csv`, os modelos deste trabalho pioram um pouco (fusão 0,861, k-NN 0,893) e a SVM fica praticamente igual (0,951).

Variantes testadas e não adotadas, porque não melhoraram na validação:
- considerar regras "quase iguais" como comuns (Jaccard ≥ 0,5 a 0,95);
- subida de encosta que também remove regras.

Os resultados completos ficam em `resultados/<método>/`: `resultados.json` traz métricas, F1 por classe e matriz de confusão; `regras.txt` traz as regras em texto e a confiança de cada regra da fusão.

### Atualização dos dados do projeto de PDI

Em 30/11/2026, o projeto de PDI tirou o *undersampling* do treino da SVM (antes ela treinava com só 355 imagens) e gerou os descritores de novo. Com os dados novos, a SVM subiu de F1 macro 0,889 para 0,953, e os modelos deste trabalho mudaram no máximo 0,010. O comparativo completo está em [`resultados/comparativo_versoes_pdi.md`](resultados/comparativo_versoes_pdi.md), e os resultados com os dados antigos ficam em `resultados/versao_anterior_pdi/`.

## Requisitos

- Python 3.12 ou mais recente
- Poetry 2.x

## 1. Instalar o Poetry

O Poetry é instalado uma única vez por máquina, fora do projeto.

### Linux (e macOS / WSL)

1. Instale com o instalador oficial:

   ```bash
   curl -sSL https://install.python-poetry.org | python3 -
   ```

2. O Poetry é instalado em `$HOME/.local/bin`. Se essa pasta ainda não estiver no PATH, adicione no final do `~/.bashrc` (ou `~/.zshrc`):

   ```bash
   export PATH="$HOME/.local/bin:$PATH"
   ```

   Depois, recarregue o terminal com `source ~/.bashrc` ou abra um terminal novo.

3. Confira a instalação:

   ```bash
   poetry --version
   ```

### Windows (PowerShell)

1. Instale com o instalador oficial:

   ```powershell
   (Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing).Content | py -
   ```

   Se o comando `py` não existir na sua máquina, troque o `py` do final por `python`.

2. O Poetry é instalado em `%APPDATA%\Python\Scripts`. Se essa pasta ainda não estiver no PATH:
   - abra **Configurações > Sistema > Sobre > Configurações avançadas do sistema > Variáveis de Ambiente**;
   - em **Variáveis de usuário**, edite a variável `Path` e adicione `%APPDATA%\Python\Scripts`.

3. Feche e abra o PowerShell (ou o VS Code) e confira a instalação:

   ```powershell
   poetry --version
   ```

### Alternativa: instalar com pipx (Linux e Windows)

Se você já usa o [pipx](https://pipx.pypa.io/), o Poetry também pode ser instalado com:

```bash
pipx install poetry
```

## 2. Instalar as bibliotecas do projeto

Na pasta do projeto (onde está o `pyproject.toml`), rode:

```bash
poetry install
```

O Poetry cria um ambiente virtual na pasta `.venv` do projeto (configurado no `poetry.toml`) e instala exatamente as versões registradas no `poetry.lock`:

| Biblioteca | Uso no projeto |
| --- | --- |
| `numpy` | Matrizes de atributos (X), rótulos (y) e cálculos da árvore e do A\* |
| `scikit-learn` | F1 macro, divisão por grupos, k-NN, GaussianNB e comparação com a árvore implementada do zero (instala também o `scipy`) |

O mesmo comando funciona no Linux e no Windows.

Se aparecer `ModuleNotFoundError: No module named 'scipy'` (ou outra biblioteca), a instalação do ambiente ficou incompleta: rode `poetry install` de novo.

## 3. Rodar o código

Os comandos são executados **a partir da pasta raiz do projeto** (onde está o `pyproject.toml`), com `python -m` e o caminho do módulo separado por pontos, sem o `.py`. Assim os imports a partir de `src` funcionam. Com o `poetry run`, o comando usa o ambiente do projeto sem precisar ativá-lo.

**Experimento completo** (cerca de 5 minutos; salva em `resultados/`):

```bash
poetry run python -m src.experimento          # descritores_kmeans.csv
poetry run python -m src.experimento otsu     # descritores_otsu.csv
```

**Testes de cada parte** (cada arquivo tem os seus em `if __name__ == "__main__":`):

```bash
poetry run python -m src.tree_decision.tree_decision
poetry run python -m src.tree_decision.rules
poetry run python -m src.a_star.A_star
poetry run python -m src.fusion.fusion
poetry run python -m src.dataset.carregar
poetry run python -m src.dataset.divisao
poetry run python -m src.testes.sklearn_comp
```

Rodar um arquivo diretamente (por exemplo, `python src/a_star/A_star.py`) dá `ModuleNotFoundError: No module named 'src'`. Para usar o botão de executar do VS Code, crie o arquivo `.vscode/settings.json` (a pasta é ignorada pelo git) com:

```json
{
    "terminal.integrated.env.linux": { "PYTHONPATH": "${workspaceFolder}" },
    "terminal.integrated.env.windows": { "PYTHONPATH": "${workspaceFolder}" }
}
```

Para ativar o ambiente e usar `python` diretamente:

- **Linux:**

  ```bash
  eval $(poetry env activate)
  ```

- **Windows (PowerShell):**

  ```powershell
  Invoke-Expression (poetry env activate)
  ```

No VS Code, selecione o interpretador do projeto com **Ctrl+Shift+P > Python: Select Interpreter** e escolha o Python da pasta `.venv`.

## Adicionar uma biblioteca nova

Use o Poetry em vez do `pip install`, para a biblioteca ficar registrada no `pyproject.toml` e no `poetry.lock`:

```bash
poetry add nome-da-biblioteca
```

Depois, faça commit dos dois arquivos. Os outros membros do grupo só precisam rodar `poetry install` de novo.

## Estrutura dos arquivos

```text
Trabalho2_IA/
├── pyproject.toml, poetry.lock, poetry.toml   # dependências (Poetry)
├── README.md
├── data/                                      # dados de entrada (vindos do projeto de PDI)
│   ├── descritores_kmeans.csv
│   ├── descritores_otsu.csv
│   ├── svm_previsoes_kmeans.csv
│   └── svm_previsoes_otsu.csv
├── resultados/                                # gerado por src/experimento.py
│   ├── kmeans/   resultados.json, regras.txt
│   └── otsu/     resultados.json, regras.txt
└── src/
    ├── experimento.py                         # roda o experimento completo
    ├── dataset/
    │   ├── carregar.py
    │   └── divisao.py
    ├── functions/
    │   └── functions.py
    ├── tree_decision/
    │   ├── tree_decision.py
    │   └── rules.py
    ├── a_star/
    │   └── A_star.py
    ├── fusion/
    │   └── fusion.py
    └── testes/
        ├── casos_teste_nao_validos.py
        └── sklearn_comp.py
```

Cada pasta de `src` tem um `__init__.py` vazio, que a marca como pacote Python. Os imports usam sempre o caminho completo a partir de `src`, por exemplo `from src.functions.functions import gini_function`.

| Arquivo | Conteúdo |
| --- | --- |
| `src/experimento.py` | Experimento completo: carrega e divide os dados, escolhe os parâmetros na validação, gera e funde as regras, treina k-NN e GaussianNB, avalia tudo no teste (com a SVM do PDI) e salva em `resultados/` |
| `src/dataset/carregar.py` | Leitura do CSV (`carregar_csv` → `X, y, grupos, nomes`), nome da foto de cada célula (`grupo_da_imagem`) e regra em texto (`regra_legivel`) |
| `src/dataset/divisao.py` | Divisão treino/validação/teste por foto (`dividir_por_foto`), com o mesmo teste da SVM do PDI |
| `src/functions/functions.py` | Funções de apoio. **Árvore:** índice de Gini, Gini ponderado, melhor corte de um atributo e melhor divisão entre atributos. **A\*:** células cobertas por uma regra (`covers_rule`), cobertura (`coverage_rule`), precisão (`precision_rule`) e regras vizinhas (`neighbors`). **Limiares:** pontos de troca de classe (`thresholds_candidates`) e quantis (`quantile_candidates`) |
| `src/tree_decision/tree_decision.py` | Gerador 1: construção da árvore de decisão (`create_tree`) e previsão (`predict_tree`) |
| `src/tree_decision/rules.py` | Extração das regras da árvore (`extract_rules`) e simplificação (`simplify_rule`) |
| `src/a_star/A_star.py` | Gerador 2: busca A\* de uma regra para uma classe (`create_astar`) e cobertura sequencial (`sequencial_coverage`) |
| `src/fusion/fusion.py` | Fusão: regras iguais (`same_rule`), separação em comuns e exclusivas (`separate_rules`), confiança (`fit_rule_confidence`), predição (`predict_rules`) e subida de encosta (`final_rules`) |
| `src/testes/casos_teste_nao_validos.py` | Casos de teste pequenos em dicionários e a função `para_X_y` |
| `src/testes/sklearn_comp.py` | Comparação da árvore implementada com a do scikit-learn |

## Formato das regras

Os dois geradores produzem regras no mesmo formato, o que permite a fusão:

```python
{
    "conds": ((1, "<=", 2.0), (0, "<=", 0.8)),   # (atributo, operador, limiar)
    "classe": "monócito",
    "n": 3,                                        # células de treino cobertas
    "origem": "arvore",                            # ou "astar"
}
```

O número do atributo é a posição da coluna em X. No exemplo, com os atributos `["razao_nc", "lobulos"]`, a regra é: SE lóbulos <= 2 E razão_NC <= 0,8 ENTÃO monócito. Com os dados reais, `regra_legivel(regra, nomes)` escreve a regra com o nome de cada atributo, por exemplo: `SE forma_nucleo_circularidade > 0.8057 ENTÃO Lymphocyte`.
