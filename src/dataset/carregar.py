import csv
from pathlib import Path

import numpy as np

# Os CSVs ficam na pasta data/ da raiz do projeto (src/dataset/carregar.py -> sobe 3 níveis)
PASTA_DADOS = Path(__file__).resolve().parents[2] / "data"
PREFIXOS = ("forma_", "cor_", "textura_")


# Nome da foto: tira a extensão e o último "_N" (índice do recorte)
# "20190526_163055_2.jpg" -> "20190526_163055"
def grupo_da_imagem(nome):
    base = Path(nome).stem
    foto, _, recorte = base.rpartition("_")
    return foto if foto and recorte.isdigit() else base


# Lê o CSV do PDI e devolve X (atributos), y (classes), grupos (fotos) e nomes dos atributos
def carregar_csv(metodo="kmeans", caminho=None):
    if caminho is None:
        caminho = PASTA_DADOS / f"descritores_{metodo}.csv"

    # utf-8-sig remove o BOM do início do arquivo
    with open(caminho, encoding="utf-8-sig", newline="") as arquivo:
        leitor = csv.DictReader(arquivo)
        nomes = [c for c in leitor.fieldnames if c.startswith(PREFIXOS)]
        linhas = [linha for linha in leitor if linha["status"] == "ok"]

    X = np.array([[float(linha[c]) for c in nomes] for linha in linhas])
    y = np.array([linha["classe"] for linha in linhas])
    grupos = np.array([grupo_da_imagem(linha["imagem"]) for linha in linhas])
    return X, y, grupos, nomes


# Troca o índice do atributo pelo nome: (39, '>', 0.0169) -> "textura_nucleo_lbp0 > 0.0169"
def regra_legivel(regra, nomes):
    conds = " E ".join(f"{nomes[a]} {op} {limiar:.4g}" for a, op, limiar in regra["conds"])
    return f"SE {conds or 'sempre'} ENTÃO {regra['classe']}"


if __name__ == "__main__":
    for metodo in ("kmeans", "otsu"):
        X, y, grupos, nomes = carregar_csv(metodo)
        classes, contagem = np.unique(y, return_counts=True)

        print(metodo)
        print("  X.shape:", X.shape)                                  # (4339, 89)
        print("  classes:", dict(zip(classes.tolist(), contagem.tolist())))
        print("  fotos:", len(set(grupos)))                           # 3252
        print("  NaN:", bool(np.isnan(X).any()))                      # False
        print("  nomes[:3]:", nomes[:3])

    print(grupo_da_imagem("20190526_163055_2.jpg"))                   # 20190526_163055
    regra = {"conds": ((39, ">", 0.01692), (2, "<=", 0.8)), "classe": "Basophil"}
    print(regra_legivel(regra, nomes))
