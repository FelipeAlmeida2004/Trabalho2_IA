"""Experimento completo: regras (árvore, A*, fusão) x k-NN x GaussianNB x SVM do PDI.

Rodar da raiz:  poetry run python -m src.experimento            (usa descritores_kmeans.csv)
                poetry run python -m src.experimento otsu       (usa descritores_otsu.csv)

1. carrega o CSV e divide por foto (treino 60% / validação 20% / teste 20%)
2. escolhe os parâmetros de cada modelo pelo F1 macro na VALIDAÇÃO
3. funde as regras da melhor árvore com as do melhor A*
4. avalia tudo UMA vez no TESTE e salva em resultados/<metodo>/
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from src.a_star.A_star import sequencial_coverage
from src.dataset.carregar import PASTA_DADOS, carregar_csv, regra_legivel
from src.dataset.divisao import dividir_por_foto
from src.functions.functions import covers_rule, quantile_candidates
from src.fusion.fusion import final_rules, fit_rule_confidence, predict_rules
from src.tree_decision.rules import extract_rules, simplify_rule
from src.tree_decision.tree_decision import create_tree, major_class

RAIZ = Path(__file__).resolve().parents[1]

# ====== Parâmetros testados na validação ======
Q = 16                                     # limiares por atributo (iguais para árvore e A*)
PROF_ARVORE = (3, 4, 5, 6, 8)              # profundidade máxima da árvore
GRADE_ASTAR = [                            # (p_min, c_min, prof_max)
    (0.9, 5, 3), (0.9, 10, 3), (0.8, 5, 3), (0.8, 10, 3),
]
MAX_EXP = 200                              # limite de expansões de cada busca A*
K_VIZINHOS = (1, 3, 5, 7, 9, 11, 15, 21)
DISTANCIAS = ("euclidean", "manhattan")


def f1_macro(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro")


# Predição de um conjunto de regras (confiança = precisão no treino; sem regra -> classe padrão)
def prever_regras(regras, X_train, y_train, X):
    conf = fit_rule_confidence(regras, X_train, y_train)
    return predict_rules(regras, conf, major_class(y_train), X)


# Fração das células que nenhuma regra cobre (vão para a classe padrão)
def sem_regra(regras, X):
    if not regras:
        return 1.0
    cobertas = np.any([covers_rule(r["conds"], X) for r in regras], axis=0)
    return float(1 - cobertas.mean())


def resumo_regras(regras, X_teste):
    n_conds = [len(r["conds"]) for r in regras]
    return {"n_regras": len(regras),
            "n_condicoes": int(sum(n_conds)),
            "media_condicoes": round(float(np.mean(n_conds)), 2) if n_conds else 0.0,
            "frac_teste_sem_regra": round(sem_regra(regras, X_teste), 3)}


# Métricas no teste
def avaliar(y_true, y_pred, classes):
    f1_classes = f1_score(y_true, y_pred, labels=classes, average=None)
    return {"f1_macro": round(float(f1_macro(y_true, y_pred)), 4),
            "acuracia": round(float(accuracy_score(y_true, y_pred)), 4),
            "f1_por_classe": {c: round(float(f), 4) for c, f in zip(classes, f1_classes)},
            "matriz_confusao": confusion_matrix(y_true, y_pred, labels=classes).tolist()}


# Previsões do SVM do projeto de PDI no mesmo conjunto de teste
def previsoes_svm(metodo):
    with open(PASTA_DADOS / f"svm_previsoes_{metodo}.csv", encoding="utf-8-sig", newline="") as f:
        linhas = [l for l in csv.DictReader(f) if l["uso"] == "teste"]
    return np.array([l["classe_real"] for l in linhas]), np.array([l["classe_predita"] for l in linhas])


def main(metodo="kmeans"):
    inicio = time.time()
    X, y, grupos, nomes = carregar_csv(metodo)
    treino, val, teste = dividir_por_foto(y, grupos)
    X_tr, y_tr, X_va, y_va, X_te, y_te = X[treino], y[treino], X[val], y[val], X[teste], y[teste]
    classes = list(np.unique(y))
    print(f"[{metodo}] treino {len(treino)}, validação {len(val)}, teste {len(teste)}")

    candidatos = quantile_candidates(X_tr, Q)
    print(f"q = {Q}: {sum(map(len, candidatos))} limiares candidatos\n")

    # ---------- 1. Árvore: escolhe a profundidade na validação ----------
    print("Árvore (F1 macro na validação):")
    melhor_arvore = (-1, None, None)
    for prof in PROF_ARVORE:
        arvore = create_tree(X_tr, y_tr, prof_max=prof, candidates=candidatos)
        regras = [simplify_rule(r) for r in extract_rules(arvore)]
        f1 = f1_macro(y_va, prever_regras(regras, X_tr, y_tr, X_va))
        print(f"  prof_max={prof}: {len(regras):3d} regras, F1 {f1:.3f}")
        if f1 > melhor_arvore[0]:
            melhor_arvore = (f1, prof, regras)
    f1_arv, prof_arv, regras_arvore = melhor_arvore
    print(f"  -> escolhida prof_max={prof_arv}\n")

    # ---------- 2. A*: escolhe (p_min, c_min, prof_max) na validação ----------
    print(f"A* com cobertura sequencial (max_exp={MAX_EXP}):")
    melhor_astar = (-1, None, None)
    for p_min, c_min, prof in GRADE_ASTAR:
        t = time.time()
        regras = sequencial_coverage(X_tr, y_tr, p_min, c_min, prof, candidatos, MAX_EXP)
        f1 = f1_macro(y_va, prever_regras(regras, X_tr, y_tr, X_va))
        print(f"  p_min={p_min} c_min={c_min:2d} prof={prof}: {len(regras):3d} regras, "
              f"F1 {f1:.3f} ({time.time() - t:.0f}s)")
        if f1 > melhor_astar[0]:
            melhor_astar = (f1, (p_min, c_min, prof), regras)
    f1_ast, param_ast, regras_astar = melhor_astar
    print(f"  -> escolhido p_min={param_ast[0]} c_min={param_ast[1]} prof={param_ast[2]}\n")

    # ---------- 3. Fusão ----------
    regras_fusao, info = final_rules(regras_arvore, regras_astar, X_tr, y_tr, X_va, y_va)
    origem = {o: sum(r["origem"] == o for r in regras_fusao) for o in ("arvore", "astar")}
    print(f"Fusão: {info} | origem das regras finais: {origem}\n")

    # ---------- 4. k-NN: atributos padronizados (escala do treino); k e distância na validação ----------
    escala = StandardScaler().fit(X_tr)
    Z_tr, Z_va, Z_te = escala.transform(X_tr), escala.transform(X_va), escala.transform(X_te)
    melhor_knn = (-1, None)
    for dist in DISTANCIAS:
        for k in K_VIZINHOS:
            knn = KNeighborsClassifier(n_neighbors=k, metric=dist).fit(Z_tr, y_tr)
            f1 = f1_macro(y_va, knn.predict(Z_va))
            if f1 > melhor_knn[0]:
                melhor_knn = (f1, (k, dist))
    f1_knn, (k, dist) = melhor_knn
    knn = KNeighborsClassifier(n_neighbors=k, metric=dist).fit(Z_tr, y_tr)
    print(f"k-NN: escolhido k={k}, distância {dist} (F1 validação {f1_knn:.3f})")

    # ---------- 5. GaussianNB (Aula 12) ----------
    nb = GaussianNB().fit(X_tr, y_tr)
    f1_nb = f1_macro(y_va, nb.predict(X_va))
    print(f"GaussianNB: F1 validação {f1_nb:.3f}\n")

    # ---------- 6. Teste (usado uma única vez) ----------
    previsoes = {
        "Árvore": prever_regras(regras_arvore, X_tr, y_tr, X_te),
        "A*": prever_regras(regras_astar, X_tr, y_tr, X_te),
        "Fusão": prever_regras(regras_fusao, X_tr, y_tr, X_te),
        "k-NN": knn.predict(Z_te),
        "GaussianNB": nb.predict(X_te),
    }
    resultados = {nome: avaliar(y_te, pred, classes) for nome, pred in previsoes.items()}
    y_svm, pred_svm = previsoes_svm(metodo)
    resultados["SVM (PDI)"] = avaliar(y_svm, pred_svm, classes)

    validacao = {"Árvore": f1_arv, "A*": f1_ast, "Fusão": info["f1"], "k-NN": f1_knn, "GaussianNB": f1_nb}
    regras_de = {"Árvore": regras_arvore, "A*": regras_astar, "Fusão": regras_fusao}
    for nome, regras in regras_de.items():
        resultados[nome].update(resumo_regras(regras, X_te))

    abrev = [c[:5] for c in classes]
    print("TESTE")
    print(f"{'modelo':12}{'F1 val':>8}{'F1 macro':>10}{'acurácia':>10}  "
          + "".join(f"{a:>7}" for a in abrev) + f"{'regras':>8}{'conds':>7}{'s/regra':>9}")
    for nome, r in resultados.items():
        val_txt = f"{validacao[nome]:.3f}" if nome in validacao else "-"
        linha = (f"{nome:12}{val_txt:>8}{r['f1_macro']:>10.3f}{r['acuracia']:>10.3f}  "
                 + "".join(f"{r['f1_por_classe'][c]:>7.3f}" for c in classes))
        if "n_regras" in r:
            linha += f"{r['n_regras']:>8}{r['n_condicoes']:>7}{r['frac_teste_sem_regra']:>9.1%}"
        print(linha)
    print("(colunas por classe = F1 de cada classe; s/regra = células de teste que nenhuma regra cobre)")

    # ---------- 7. Salvar ----------
    pasta = RAIZ / "resultados" / metodo
    pasta.mkdir(parents=True, exist_ok=True)
    resumo = {
        "metodo": metodo, "classes": classes,
        "tamanhos": {"treino": len(treino), "validacao": len(val), "teste": len(teste)},
        "parametros": {"q": Q, "max_exp": MAX_EXP, "arvore_prof_max": prof_arv,
                       "astar_p_min_c_min_prof": param_ast, "knn_k": k, "knn_distancia": dist},
        "fusao": {**info, "origem": origem},
        "f1_validacao": {n: round(float(v), 4) for n, v in validacao.items()},
        "teste": resultados,
    }
    (pasta / "resultados.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(pasta / "regras.txt", "w", encoding="utf-8") as f:
        conf = fit_rule_confidence(regras_fusao, X_tr, y_tr)
        for nome, regras in regras_de.items():
            f.write(f"===== {nome} ({len(regras)} regras) =====\n")
            for r in regras:
                f.write(regra_legivel(r, nomes) + f"   [cobre {r['n']} no treino, origem {r['origem']}]\n")
            f.write("\n")
        f.write("===== Fusão: confiança (precisão no treino) de cada regra =====\n")
        for r, c in sorted(zip(regras_fusao, conf), key=lambda t: -t[1]):
            f.write(f"{c:.3f}  {regra_legivel(r, nomes)}\n")
    print(f"\nSalvo em {pasta.relative_to(RAIZ)}/ (resultados.json, regras.txt). "
          f"Tempo total: {(time.time() - inicio) / 60:.1f} min")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "kmeans")
