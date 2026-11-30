import numpy as np
# ====== Árvore de Decisão ======

# Função de Gini
def gini_function(labels):
    total = len(labels)
    
    classes = {}
    soma = 0.0

    if total == 0:
        return 0.0

    for classe in labels:
        classes[classe] = classes.get(classe, 0) + 1

    for qnt in classes.values():
        p = qnt / total
        soma += p ** 2

    return 1 - soma


# Gini Ponderado
def gini_balanced_function(labels_left, labels_right):
    total = len(labels_left) + len(labels_right)
    return ((len(labels_left) / total) * gini_function(labels_left) + 
            (len(labels_right) / total) * gini_function(labels_right))


# Limiares de um atributo: pontos médios onde a classe troca
def change_points(values, labels):
    classes_for_values = {}

    # Mapea o valor com a classe correspondente -> {0.5: {"A", "B"}}
    for value, label in zip(values, labels):
        classes_for_values.setdefault(value, set()).add(label)

    sorted_values = sorted(classes_for_values)
    points = []

    # Válida os pares de classes dois a dois -> (a, b)
    for a, b in zip(sorted_values[:-1], sorted_values[1:]):
        ca, cb = classes_for_values[a], classes_for_values[b]

        if len(ca) == 1 and ca == cb: # Verifica se houve a troca de classes
            continue
        points.append((a + b) / 2)
    return points


# Função que válida o melhor corte (baseado em um atributo)
# thresholds = None -> testa os pontos de troca de classe; senão, testa só os limiares dados
def best_cut(values, labels, thresholds=None):
    values, labels = np.asarray(values), np.asarray(labels)
    best_threshold, best_gini = None, float("inf")

    if thresholds is None:
        thresholds = change_points(values, labels)

    for threshold in thresholds:
        go_left = values <= threshold

        # Corte que deixa um lado vazio não divide nada
        if go_left.all() or not go_left.any():
            continue

        gini = gini_balanced_function(labels[go_left], labels[~go_left])
        if gini < best_gini:
            best_threshold, best_gini = threshold, gini

    return best_threshold, best_gini


# Válida a melhor divisão (baseado no melhor atributo)
# candidates = lista de limiares por atributo (None -> pontos de troca de classe)
def best_divider(x, y, candidates=None):
    best_attribute, best_threshold, best_gini = None, None, float("inf")

    for j in range(x.shape[1]):
        thresholds = None if candidates is None else candidates[j]
        threshold, gini = best_cut(x[:, j], y, thresholds)

        if gini < best_gini:
            best_attribute, best_threshold, best_gini = j, threshold, gini

    return best_attribute, best_threshold, best_gini



# ====== A* ======

# Verifica se o limiar de cada atributo cobre a regra gerada
def covers_rule(conds, X):
    mask = np.ones(len(X), dtype=bool)

    for attribute, operator, threshold in conds:
        if operator == '<=':
            mask &= X[:, attribute] <= threshold
        else:
            mask &= X[:, attribute] > threshold
    return mask


# Conta a quantidade de valores Verdadeiros, verificando a cobetura das regras
def coverage_rule(mask, y, label):
    return int(((y == label) & mask).sum())


def precision_rule(mask, y, label):
    coverage = mask.sum()

    if coverage == 0:
        return 0.0
    return coverage_rule(mask, y, label) / coverage


# Cria uma lista de limiares candidatos (pontos de troca de classe de cada atributo)
def thresholds_candidates(X, y):
    return [change_points(X[:, j], y) for j in range(X.shape[1])]


# Limiares candidatos por quantis: q valores por atributo, calculados só no treino.
# Reduz de milhares para no máximo q limiares por atributo (usado nos dados reais).
def quantile_candidates(X, q=16):
    probs = np.linspace(0, 1, q + 2)[1:-1]          # sem o mínimo e o máximo
    return [np.unique(np.quantile(X[:, j], probs)).tolist() for j in range(X.shape[1])]


def neighbors(conds, candidates):
    used = {(attribute, operator) for attribute, operator, _ in conds}
    children = []

    for j, thresholds in enumerate(candidates):
        for op in ("<=", ">"):
            if (j, op) in used:
                continue
            for thr in thresholds:
                children.append(conds + ((j, op, thr),))
    return children