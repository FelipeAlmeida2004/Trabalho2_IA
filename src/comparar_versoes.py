"""Compara os resultados do experimento com os dados antigos e os atuais do projeto de PDI.

Rodar da raiz:  poetry run python -m src.comparar_versoes

Lê   resultados/versao_anterior_pdi/<metodo>/resultados.json  (CSVs do PDI de 28/11, commit 2da66eb)
     resultados/<metodo>/resultados.json                     (CSVs do PDI de 30/11, commit f0b29f7)
Gera resultados/comparativo_versoes_pdi.md
"""
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
PASTA = RAIZ / "resultados"
METODOS = ("kmeans", "otsu")
MODELOS_IA = ("Árvore", "A*", "Fusão", "k-NN", "GaussianNB")


def ler(caminho):
    return json.loads(caminho.read_text(encoding="utf-8"))


def num(v, casas=3):
    return f"{v:.{casas}f}".replace(".", ",")


def dif(novo, antigo):
    d = novo - antigo
    return ("+" if d > 0 else "") + num(d) if abs(d) >= 0.0005 else "0"


def tabela_metodo(metodo, antes, depois):
    linhas = [f"### {'k-means' if metodo == 'kmeans' else 'Otsu'}", "",
              "| Modelo | F1 macro antes | F1 macro depois | Diferença | Acurácia antes | Acurácia depois | Diferença |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for modelo in (*MODELOS_IA, "SVM (PDI)"):
        a, d = antes["teste"][modelo], depois["teste"][modelo]
        nome = f"**{modelo}**" if modelo == "SVM (PDI)" else modelo
        linhas.append(f"| {nome} | {num(a['f1_macro'])} | {num(d['f1_macro'])} | {dif(d['f1_macro'], a['f1_macro'])} "
                      f"| {num(a['acuracia'])} | {num(d['acuracia'])} | {dif(d['acuracia'], a['acuracia'])} |")

    linhas += ["", "Parâmetros escolhidos na validação e tamanho dos conjuntos de regras:", "",
               "| | Antes | Depois |", "| --- | --- | --- |"]
    pa, pd = antes["parametros"], depois["parametros"]
    linhas.append(f"| Profundidade da árvore | {pa['arvore_prof_max']} | {pd['arvore_prof_max']} |")
    linhas.append(f"| A\\* (p_min, c_min, prof) | {tuple(pa['astar_p_min_c_min_prof'])} | {tuple(pd['astar_p_min_c_min_prof'])} |")
    linhas.append(f"| k-NN (k, distância) | {pa['knn_k']}, {pa['knn_distancia']} | {pd['knn_k']}, {pd['knn_distancia']} |")
    for modelo in ("Árvore", "A*", "Fusão"):
        a, d = antes["teste"][modelo], depois["teste"][modelo]
        linhas.append(f"| {modelo}: regras / condições | {a['n_regras']} / {a['n_condicoes']} "
                      f"| {d['n_regras']} / {d['n_condicoes']} |")
    a, d = antes["teste"]["Fusão"], depois["teste"]["Fusão"]
    linhas.append(f"| Fusão: teste sem regra (vai para a classe padrão) | {a['frac_teste_sem_regra']:.1%} "
                  f"| {d['frac_teste_sem_regra']:.1%} |".replace(".", ","))
    return linhas


def main():
    antes = {m: ler(PASTA / "versao_anterior_pdi" / m / "resultados.json") for m in METODOS}
    depois = {m: ler(PASTA / m / "resultados.json") for m in METODOS}

    maior = max(abs(depois[m]["teste"][mod][met] - antes[m]["teste"][mod][met])
                for m in METODOS for mod in MODELOS_IA for met in ("f1_macro", "acuracia"))
    tam = depois["kmeans"]["tamanhos"]

    texto = [
        "# Comparativo: dados antigos x dados atuais do projeto de PDI",
        "",
        "Este arquivo é gerado por `python -m src.comparar_versoes`.",
        "",
        "## O que mudou nos dados",
        "",
        "O projeto de PDI ([github.com/JoaoLuisVignoli/Projeto_PDI](https://github.com/JoaoLuisVignoli/Projeto_PDI)) "
        "mudou o treino da SVM no commit `f0b29f7` (30/11/2026):",
        "",
        "- **Antes** (commit `2da66eb`, 28/11): a SVM fazia *undersampling* e treinava com só 355 imagens "
        "(71 por classe, o tamanho da menor classe, Basophil).",
        "- **Depois** (commit `f0b29f7`): a SVM treina com todas as 3491 imagens de treino e usa pesos por classe. "
        "O conjunto de teste continua o mesmo (as mesmas 650 fotos e 848 células).",
        "",
        "No mesmo commit, os CSVs de descritores foram gerados de novo, com o mesmo `gerar_descritores.py`. "
        "Cerca de 27% das células têm diferenças pequenas nos atributos (sobretudo nas medidas do citoplasma), "
        "provavelmente por diferenças de versão de bibliotecas ou pela aleatoriedade do k-means.",
        "",
        "Foram atualizados em `data/`:",
        "",
        "- `svm_previsoes_kmeans.csv` e `svm_previsoes_otsu.csv`: previsões da SVM nova;",
        "- `descritores_kmeans.csv` e `descritores_otsu.csv`: descritores regenerados.",
        "",
        "Os resultados com os dados antigos ficam em `resultados/versao_anterior_pdi/`. "
        "O código do experimento e a divisão dos dados são os mesmos nas duas execuções "
        f"(treino {tam['treino']}, validação {tam['validacao']}, teste {tam['teste']}).",
        "",
        "## Resultados no teste",
        "",
    ]
    for m in METODOS:
        texto += tabela_metodo(m, antes[m], depois[m]) + [""]

    a_svm, d_svm = antes["kmeans"]["teste"]["SVM (PDI)"], depois["kmeans"]["teste"]["SVM (PDI)"]
    melhor_ia = max(MODELOS_IA, key=lambda mod: depois["kmeans"]["teste"][mod]["f1_macro"])
    texto += [
        "## Conclusão",
        "",
        f"- **Modelos do trabalho de IA:** a troca dos descritores mudou pouco os resultados. "
        f"A maior diferença no teste, em F1 macro ou acurácia, foi de {num(maior)}. "
        "Mudanças pequenas nos atributos alteram alguns limiares e, com isso, o número de regras, "
        "mas não o desempenho de forma relevante.",
        f"- **SVM do PDI:** subiu de F1 macro {num(a_svm['f1_macro'])} para {num(d_svm['f1_macro'])} "
        f"(acurácia {num(a_svm['acuracia'])} → {num(d_svm['acuracia'])}, k-means). "
        "A melhora vem da remoção do *undersampling*, não dos descritores. "
        "Com os descritores novos e o código antigo, a SVM continua em cerca de 0,89.",
        f"- **Efeito na comparação:** antes, a SVM ficava abaixo do k-NN e empatava com a fusão. "
        f"Agora ela é o melhor modelo da tabela, à frente do melhor modelo do trabalho ({melhor_ia}, "
        f"F1 macro {num(depois['kmeans']['teste'][melhor_ia]['f1_macro'])}).",
        "- A SVM treina com treino + validação (3491 células, com validação cruzada interna para C e gamma). "
        "Os modelos deste trabalho treinam só com o treino (2618) e usam a validação para escolher parâmetros. "
        "Parte da vantagem da SVM pode vir dessa diferença.",
        "",
    ]
    saida = PASTA / "comparativo_versoes_pdi.md"
    saida.write_text("\n".join(texto), encoding="utf-8")
    print(f"Salvo em {saida.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
