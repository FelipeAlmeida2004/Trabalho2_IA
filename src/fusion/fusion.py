
import numpy as np
from src.functions.functions import covers_rule, precision_rule
from src.tree_decision.tree_decision import major_class
from sklearn.metrics import f1_score


# Verifica se as regras que chegam a mesma classe são iguais e se significam a mesma coisa
def same_rule(rule_a, rule_b, X):
    if rule_a["classe"] != rule_b["classe"]:
        return False

    mask_a = covers_rule(rule_a["conds"], X)
    mask_b = covers_rule(rule_b["conds"], X)

    return np.array_equal(mask_a, mask_b)

def separate_rules(rule_tree, rule_astar, X):
    common, ex_astar, used = [], [], set()

    for b in rule_astar:
        pair = None
        for i, a in enumerate(rule_tree):
            if i not in used and same_rule(a, b, X):
                pair = i
                break

        if pair is None:
            ex_astar.append(b)
        else:
            used.add(pair)
            # Seleciona a menor codição de regras dentre as comuns
            shorter = min(rule_tree[pair], b, key=lambda r: len(r["conds"]))
            common.append(shorter)

    ex_tree = [a for i, a in enumerate(rule_tree) if i not in used]
    return common, ex_astar, ex_tree


# Define quais regras são mais confiavéis
def fit_rule_confidence(rules, X_train, y_train):
    conf = []
    for rule in rules:
        mask = covers_rule(rule["conds"], X_train)
        conf.append(precision_rule(mask,  y_train, rule["classe"]))
    return np.array(conf)



def predict_rules(rules, conf, default_class, X):
    if len(rules) == 0:
        return np.full(len(X), default_class)
    fires = np.array([covers_rule(rule["conds"], X) for rule in rules])   
    preds = []

    for k in range(len(X)):
        active = np.flatnonzero(fires[:, k])            
        if len(active) == 0:                            
            preds.append(default_class)
            continue

        candidates = {rules[i]["classe"] for i in active}
        if len(candidates) == 1:                        
            preds.append(candidates.pop())
            continue

        best = active[conf[active].argmax()]          
        preds.append(rules[best]["classe"])

    return np.array(preds)


def final_rules(rule_tree, rule_astar, X_train, y_train, X_val, y_val): 
    common, ex_astar, ex_tree = separate_rules(rule_tree, rule_astar, X_train)
    default_class = major_class(y_train)

    def score(rules):
        conf = fit_rule_confidence(rules, X_train, y_train)
        pred = predict_rules(rules, conf, default_class, X_val)
        return f1_score(y_val, pred, average="macro")

    current = list(common)
    candidates = ex_tree + ex_astar
    best_score = score(current)

    while candidates:
        scores = [score(current + [cand]) for cand in candidates]
        j = int(np.argmax(scores))

        if scores[j] <= best_score:
            break

        best_score = scores[j]
        current.append(candidates.pop(j))

    info = {
        "comuns": len(common), "ex_tree": len(ex_tree), "ex_astar": len(ex_astar),
        "regras_finais": len(current), "f1": round(best_score, 3)
    }
    return current, info

if __name__ == "__main__":
    from src.testes.casos_teste_nao_validos import para_X_y, caso_10_celulas, caso_repetido
    from src.tree_decision.tree_decision import create_tree
    from src.tree_decision.rules import extract_rules, simplify_rule
    from src.a_star.A_star import sequencial_coverage

    def generate(X, y):
        rule_tree = [simplify_rule(r) for r in extract_rules(create_tree(X, y))]
        rule_astar = sequencial_coverage(X, y)
        return rule_tree, rule_astar

    def show(title, rules):
        print(f"  {title} ({len(rules)}):")
        for r in rules:
            print("    ", r["classe"], r["conds"], "|", r["origem"])

    def errors(rules, X, y):
        conf = fit_rule_confidence(rules, X, y)
        pred = predict_rules(rules, conf, major_class(y), X)
        return int((pred != y).sum())

    # 1. Separação em comuns e exclusivas
    for name, case, attributes in (("caso_10_celulas", caso_10_celulas, ["razao_nc", "lobulos"]),
                                   ("caso_repetido", caso_repetido, ["x"])):
        X, y = para_X_y(case, attributes)
        common, ex_astar, ex_tree = separate_rules(*generate(X, y), X)
        print(name)
        show("comuns", common)
        show("exclusivas da árvore", ex_tree)
        show("exclusivas do A*", ex_astar)
    # Esperado: caso_10_celulas -> 2 comuns, 1 excl. árvore, 1 excl. A*
    #           caso_repetido   -> 3 comuns, nenhuma exclusiva

    # 2. Predição (caso_10_celulas)
    X, y = para_X_y(caso_10_celulas, ["razao_nc", "lobulos"])
    rule_tree, rule_astar = generate(X, y)
    common, ex_astar, ex_tree = separate_rules(rule_tree, rule_astar, X)
    conflict = [
        {"conds": ((1, "<=", 2),), "classe": "linfócito"},
        {"conds": ((1, ">", 2),), "classe": "neutrófilo"},
        {"conds": ((0, "<=", 0.49), (1, "<=", 2)), "classe": "monócito"},
    ]
    print("erros (esperado 3, 0, 1, 6):")
    print("  só comuns:              ", errors(common, X, y))
    print("  comuns + excl. árvore:  ", errors(common + ex_tree, X, y))
    print("  conflito:               ", errors(conflict, X, y))
    print("  sem regras:             ", errors([], X, y))

    # 3. Conjunto final (aqui a validação é o próprio treino, só para testar)
    final, info = final_rules(rule_tree, rule_astar, X, y, X, y)
    print("final_rules:", info)
    show("regras finais", final)
