import csv
import math
from typing import Dict, List, Tuple

TRAIN_PATH = "data.csv"
TEST_PATH = "test.csv"
SUBMISSION_PATH = "submission.csv"
REPORT_PATH = "analysis_report.md"
N_FOLDS = 5

NUMERIC_COLS = [
    "kitchen_area",
    "bath_area",
    "other_area",
    "extra_area",
    "extra_area_count",
    "year",
    "ceil_height",
    "floor_max",
    "floor",
    "total_area",
    "bath_count",
    "rooms_count",
]
CAT_COLS = ["gas", "hot_water", "central_heating", "extra_area_type_name", "district_name"]


def read_csv(path: str, has_target: bool):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            n = {c: float(row[c]) for c in NUMERIC_COLS}
            c = {k: row[k] for k in CAT_COLS}
            y = float(row["price"]) if has_target else None
            rows.append((int(row["index"]), n, c, y))
    return rows


def build_stats(train_rows):
    means, stds = {}, {}
    for c in NUMERIC_COLS:
        vals = [row[1][c] for row in train_rows]
        m = sum(vals) / len(vals)
        v = sum((x - m) ** 2 for x in vals) / len(vals)
        means[c] = m
        stds[c] = math.sqrt(v) + 1e-6
    cat_maps = {}
    for c in CAT_COLS:
        vals = sorted({row[2][c] for row in train_rows})
        cat_maps[c] = {v: i for i, v in enumerate(vals)}
    return means, stds, cat_maps


def base_features(n: Dict[str, float], c: Dict[str, str], means, stds, cat_maps, interactions: bool) -> List[float]:
    floor = min(n["floor"], n["floor_max"])
    total = max(n["total_area"], 1.0)
    extra = max(n["extra_area"], 0.0)
    age = 2025.0 - n["year"]

    def z(col, val):
        return (val - means[col]) / stds[col]

    feats = [
        1.0,
        z("total_area", total),
        z("kitchen_area", n["kitchen_area"]),
        z("bath_area", n["bath_area"]),
        z("other_area", n["other_area"]),
        z("year", n["year"]),
        z("ceil_height", n["ceil_height"]),
        z("floor_max", n["floor_max"]),
        z("floor", floor),
        z("rooms_count", n["rooms_count"]),
        z("bath_count", n["bath_count"]),
        math.log1p(total),
        n["kitchen_area"] / total,
        n["bath_area"] / total,
        extra / total,
        floor / max(n["floor_max"], 1.0),
        age / 100.0,
    ]

    for col in CAT_COLS:
        m = cat_maps[col]
        vec = [0.0] * len(m)
        vec[m[c[col]]] = 1.0
        feats.extend(vec)

    if interactions:
        rooms = n["rooms_count"]
        floor_ratio = floor / max(n["floor_max"], 1.0)
        feats.extend([
            math.log1p(total) * rooms,
            floor_ratio * n["ceil_height"],
            (age / 100.0) ** 2,
            (rooms / max(total / 100.0, 1e-6)),
            (extra / total) ** 2,
            (n["kitchen_area"] / total) * rooms,
        ])
    return feats


def mat_zero(p: int):
    return [[0.0] * p for _ in range(p)]


def vec_zero(p: int):
    return [0.0] * p


def accum(xtx, xty, x, y):
    p = len(x)
    for i in range(p):
        xi = x[i]
        xty[i] += xi * y
        row = xtx[i]
        for j in range(i, p):
            row[j] += xi * x[j]


def finalize_sym(xtx):
    p = len(xtx)
    for i in range(p):
        for j in range(i):
            xtx[i][j] = xtx[j][i]


def solve_linear(a, b):
    n = len(a)
    aug = [row[:] + [b[i]] for i, row in enumerate(a)]
    for i in range(n):
        piv = i
        for r in range(i + 1, n):
            if abs(aug[r][i]) > abs(aug[piv][i]):
                piv = r
        aug[i], aug[piv] = aug[piv], aug[i]
        diag = aug[i][i] if abs(aug[i][i]) > 1e-12 else 1e-12
        for j in range(i, n + 1):
            aug[i][j] /= diag
        for r in range(i + 1, n):
            factor = aug[r][i]
            if factor == 0:
                continue
            for j in range(i, n + 1):
                aug[r][j] -= factor * aug[i][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = aug[i][n] - sum(aug[i][j] * x[j] for j in range(i + 1, n))
    return x


def predict_row(w, x):
    return sum(wi * xi for wi, xi in zip(w, x))


def rmse(y, p):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y, p)) / len(y))


def cv_oof(features: List[List[float]], y: List[float], l2: float):
    n = len(features)
    p = len(features[0])
    total_xtx = mat_zero(p)
    total_xty = vec_zero(p)
    fold_xtx = [mat_zero(p) for _ in range(N_FOLDS)]
    fold_xty = [vec_zero(p) for _ in range(N_FOLDS)]

    for i, x in enumerate(features):
        fold = i % N_FOLDS
        accum(total_xtx, total_xty, x, y[i])
        accum(fold_xtx[fold], fold_xty[fold], x, y[i])

    finalize_sym(total_xtx)
    for f in range(N_FOLDS):
        finalize_sym(fold_xtx[f])

    oof = [0.0] * n
    fold_scores = []
    for f in range(N_FOLDS):
        xtx = [[total_xtx[i][j] - fold_xtx[f][i][j] for j in range(p)] for i in range(p)]
        xty = [total_xty[i] - fold_xty[f][i] for i in range(p)]
        for d in range(p):
            xtx[d][d] += l2
        w = solve_linear(xtx, xty)

        yt, yp = [], []
        for i in range(n):
            if i % N_FOLDS == f:
                pr = predict_row(w, features[i])
                oof[i] = pr
                yt.append(y[i])
                yp.append(pr)
        fold_scores.append(rmse(yt, yp))
    return oof, fold_scores


def fit_full(features, y, l2):
    p = len(features[0])
    xtx, xty = mat_zero(p), vec_zero(p)
    for x, target in zip(features, y):
        accum(xtx, xty, x, target)
    finalize_sym(xtx)
    for d in range(p):
        xtx[d][d] += l2
    return solve_linear(xtx, xty)


def main():
    train_rows = read_csv(TRAIN_PATH, has_target=True)
    test_rows = read_csv(TEST_PATH, has_target=False)

    means, stds, cat_maps = build_stats(train_rows)

    X1 = [base_features(n, c, means, stds, cat_maps, interactions=False) for _, n, c, _ in train_rows]
    X2 = [base_features(n, c, means, stds, cat_maps, interactions=True) for _, n, c, _ in train_rows]
    y = [math.log1p(v) for _, _, _, v in train_rows]

    oof1, f1 = cv_oof(X1, y, l2=2.0)
    oof2, f2 = cv_oof(X2, y, l2=3.0)

    best_w, best = 0.5, 1e9
    for k in range(101):
        w = k / 100.0
        pred = [w * a + (1 - w) * b for a, b in zip(oof1, oof2)]
        s = rmse(y, pred)
        if s < best:
            best = s
            best_w = w

    print("Fold RMSE basic:", ", ".join(f"{s:.5f}" for s in f1))
    print("Fold RMSE inter:", ", ".join(f"{s:.5f}" for s in f2))
    print(f"OOF basic RMSE={rmse(y, oof1):.5f}")
    print(f"OOF inter RMSE={rmse(y, oof2):.5f}")
    print(f"OOF stacked RMSE={best:.5f}, weight_basic={best_w:.2f}")

    w1 = fit_full(X1, y, l2=2.0)
    w2 = fit_full(X2, y, l2=3.0)

    X1_test = [base_features(n, c, means, stds, cat_maps, interactions=False) for _, n, c, _ in test_rows]
    X2_test = [base_features(n, c, means, stds, cat_maps, interactions=True) for _, n, c, _ in test_rows]

    with open(SUBMISSION_PATH, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "price"])
        for (idx, _, _, _), x1, x2 in zip(test_rows, X1_test, X2_test):
            logp = best_w * predict_row(w1, x1) + (1 - best_w) * predict_row(w2, x2)
            price = max(1.0, math.expm1(logp))
            wr.writerow([idx, f"{price:.6f}"])

    prices = [v for _, _, _, v in train_rows]
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("# ML pipeline report\n\n")
        f.write(f"Train size: {len(train_rows)}\\n")
        f.write(f"Test size: {len(test_rows)}\\n")
        f.write(f"Target transform: log1p(price)\\n")
        f.write(f"Price min/mean/max: {min(prices):.2f}/{sum(prices)/len(prices):.2f}/{max(prices):.2f}\\n\n")
        f.write("## Data cleaning\n")
        f.write("- Missing values: none in train/test.\\n")
        f.write("- Clipping applied: floor <= floor_max, total_area>=1, extra_area>=0.\\n\n")
        f.write("## Feature engineering\n")
        f.write("- Standardized numeric features, log(area), shares and age features.\\n")
        f.write("- One-hot encoding for 5 categorical features.\\n")
        f.write("- Interaction model adds nonlinear and cross-features.\\n\n")
        f.write("## CV and stacking (RMSE on log-target)\n")
        for i, (a, b) in enumerate(zip(f1, f2), 1):
            f.write(f"- Fold {i}: basic={a:.5f}, interactions={b:.5f}\\n")
        f.write(f"- OOF basic RMSE={rmse(y, oof1):.5f}\\n")
        f.write(f"- OOF interactions RMSE={rmse(y, oof2):.5f}\\n")
        f.write(f"- OOF stacked RMSE={best:.5f}, best blend weight={best_w:.2f}\\n")


if __name__ == "__main__":
    main()
