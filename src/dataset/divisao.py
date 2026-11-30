import csv

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from src.dataset.carregar import PASTA_DADOS


# Fotos que o SVM do projeto de PDI usou como teste (as mesmas para kmeans e otsu)
def fotos_teste_svm(caminho=PASTA_DADOS / "svm_previsoes_kmeans.csv"):
    with open(caminho, encoding="utf-8-sig", newline="") as arquivo:
        return {linha["grupo"] for linha in csv.DictReader(arquivo) if linha["uso"] == "teste"}


# Treino 60% / validação 20% / teste 20%, sem separar células da mesma foto.
# Teste = mesmo do SVM (~20%). O resto (~80%) é dividido em 4 partes estratificadas
# por classe e agrupadas por foto: 1 parte vira validação (~20% do total), 3 viram treino (~60%).
def dividir_por_foto(y, grupos, seed=1):
    teste = np.isin(grupos, list(fotos_teste_svm()))
    idx_teste = np.flatnonzero(teste)
    resto = np.flatnonzero(~teste)

    sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    i_treino, i_val = next(sgkf.split(np.zeros(len(resto)), y[resto], grupos[resto]))
    return resto[i_treino], resto[i_val], idx_teste


if __name__ == "__main__":
    from src.dataset.carregar import carregar_csv

    X, y, grupos, nomes = carregar_csv("kmeans")
    treino, val, teste = dividir_por_foto(y, grupos)
    classes = np.unique(y)

    print(f"{'':10}{'n':>6}{'%':>7}  " + "  ".join(f"{c[:5]:>6}" for c in classes))
    for nome, idx in (("treino", treino), ("validação", val), ("teste", teste)):
        por_classe = [int((y[idx] == c).sum()) for c in classes]
        print(f"{nome:10}{len(idx):>6}{100 * len(idx) / len(y):>6.1f}%  "
              + "  ".join(f"{n:>6}" for n in por_classe))
    # Esperado no teste (igual ao SVM): Basophil 18, Eosinophil 62, Lymphocyte 206, Monocyte 47, Neutrophil 515

    # Nenhuma foto pode aparecer em duas partes, e toda célula está em exatamente uma parte
    g_tr, g_val, g_te = set(grupos[treino]), set(grupos[val]), set(grupos[teste])
    print("fotos em comum:", len(g_tr & g_val), len(g_tr & g_te), len(g_val & g_te))   # 0 0 0
    print("todas as células usadas uma vez:",
          sorted(np.concatenate([treino, val, teste]).tolist()) == list(range(len(y))))  # True
