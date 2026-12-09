"""Turn the checked-in results into LaTeX fragments used by relatorio.tex.

Every number in the report that comes from an experiment is read here from the CSV and model
files in reports/, so the PDF always matches the committed results. Only the standard library is
used.
"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "generated"


def rows(path: str) -> list[dict[str, str]]:
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def num(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", "{,}")


def pct(value: float, digits: int = 2) -> str:
    return num(100 * value, digits) + "\\%"


def ratio(row: dict[str, str], kind: str) -> float:
    return int(row[f"{kind}_correct"]) / int(row[f"{kind}_count"])


def pooled(selected: list[dict[str, str]], kind: str) -> float:
    return sum(int(r[f"{kind}_correct"]) for r in selected) / sum(
        int(r[f"{kind}_count"]) for r in selected
    )


def macro(name: str, value: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


def table_body(lines: list[list[str]]) -> str:
    return "".join(" & ".join(cells) + " \\\\\n" for cells in lines)


def properties(path: str) -> dict[str, str]:
    text = (ROOT / path).read_text(encoding="utf-8").splitlines()
    return dict(line.split("=", 1) for line in text if "=" in line and not line.startswith("#"))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    macros = []

    holdout = properties("reports/holdout-model.properties")
    for key, name in (
        ("validation.original_percent", "HoldoutOriginal"),
        ("validation.mild_percent", "HoldoutMild"),
        ("validation.standard_percent", "HoldoutStandard"),
    ):
        macros.append(macro(name, num(float(holdout[key]), 2) + "\\%"))
    macros.append(macro("HoldoutMse", num(float(holdout["validation.mse"]), 4)))

    members = rows("reports/raw-runs.csv")
    best = min(members, key=lambda r: float(r["validation_mse"]))
    epochs = [int(r["best_epoch"]) for r in members]
    mses = [float(r["validation_mse"]) for r in members]
    accs = [float(r["validation_accuracy"]) for r in members]
    history = rows("reports/raw-history.csv")
    macros += [
        macro("MemberCount", str(len(members))),
        macro("MemberEpochMin", str(min(epochs))),
        macro("MemberEpochMax", str(max(epochs))),
        macro("MemberEpochMean", num(sum(epochs) / len(epochs), 1)),
        macro("MemberMseMin", num(min(mses), 4)),
        macro("MemberMseMax", num(max(mses), 4)),
        macro("MemberMseMean", num(sum(mses) / len(mses), 4)),
        macro("MemberAccMin", pct(min(accs))),
        macro("MemberAccMax", pct(max(accs))),
        macro("BestSeed", best["seed"]),
        macro("BestEpoch", best["best_epoch"]),
        macro("BestEpochs", str(int(history[-1]["epoch"]))),
        macro("BestTrainMse", num(float(best["train_mse"]), 4)),
        macro("BestValidationMse", num(float(best["validation_mse"]), 4)),
        macro("InitialMse", num(float(history[0]["validation_mse"]), 2)),
        macro("FirstEpochMse", num(float(history[1]["validation_mse"]), 3)),
    ]
    with (OUT / "members.csv").open("w", encoding="utf-8") as handle:
        handle.write("rank,validation_mse\n")
        for rank, value in enumerate(sorted(mses), start=1):
            handle.write(f"{rank},{value}\n")

    averaging = rows("reports/experiments/averaging.csv")
    lines = []
    for seed in sorted({r["split_seed"] for r in averaging}):
        single = next(r for r in averaging if r["split_seed"] == seed and r["profile"] == "single")
        mean = next(r for r in averaging if r["split_seed"] == seed and r["profile"] != "single")
        lines.append(
            [seed]
            + [pct(ratio(single, k)) for k in ("original", "mild", "standard")]
            + [pct(ratio(mean, k)) for k in ("original", "mild", "standard")]
        )
    single_all = [r for r in averaging if r["profile"] == "single"]
    mean_all = [r for r in averaging if r["profile"] != "single"]
    lines.append(
        ["\\textbf{Total}"]
        + [f"\\textbf{{{pct(pooled(single_all, k))}}}" for k in ("original", "mild", "standard")]
        + [f"\\textbf{{{pct(pooled(mean_all, k))}}}" for k in ("original", "mild", "standard")]
    )
    (OUT / "averaging.tex").write_text(table_body(lines), encoding="utf-8")
    for kind, name in (("original", "Original"), ("mild", "Mild"), ("standard", "Standard")):
        macros.append(macro(f"Single{name}", pct(pooled(single_all, kind))))
        macros.append(macro(f"Average{name}", pct(pooled(mean_all, kind))))
        gain = 100 * (pooled(mean_all, kind) - pooled(single_all, kind))
        macros.append(macro(f"AverageGain{name}", num(gain, 2)))

    loss = rows("reports/experiments/loss-comparison.csv")
    lines = []
    for profile, label in (("mse", "Erro quadrático"), ("smooth-accuracy", "\\textit{Smooth-accuracy}")):
        chosen = [r for r in loss if r["profile"] == profile]
        lines.append([label] + [pct(pooled(chosen, k)) for k in ("original", "mild", "standard")])
    (OUT / "loss.tex").write_text(table_body(lines), encoding="utf-8")

    names = {
        "baseline": "Sem aumento de dados",
        "standard": "Aumento à intensidade padrão",
        "selected": "Aumento fixo (0,82/0,75)",
        "extended": "Aumento fixo, até 180 épocas",
        "mixed": "Mistura de intensidades",
        "shift-focused": "Reforço de deslocamentos",
        "mse": "Mistura, erro quadrático",
    }
    lines = []
    for r in rows("reports/experiments/raw.csv"):
        lines.append([
            names[r["profile"]],
            pct(float(r["original_accuracy"])),
            pct(float(r["mild_accuracy"])),
            pct(float(r["augmented_accuracy"])),
            num(float(r["validation_mse"]), 4),
        ])
    (OUT / "profiles.tex").write_text(table_body(lines), encoding="utf-8")
    profiles = {r["profile"]: r for r in rows("reports/experiments/raw.csv")}
    macros.append(macro("BaselineMild", pct(float(profiles["baseline"]["mild_accuracy"]))))
    macros.append(macro("BaselineStandard", pct(float(profiles["baseline"]["augmented_accuracy"]))))
    macros.append(macro("MixedMild", pct(float(profiles["mixed"]["mild_accuracy"]))))
    macros.append(macro("MixedStandard", pct(float(profiles["mixed"]["augmented_accuracy"]))))

    cv_names = {
        "mixed": "Mistura, entropia cruzada",
        "mse": "Mistura, erro quadrático",
        "gentle": "Aumento fixo a 0,55",
        "lighter-average": "Aumento fixo, média móvel 0,994",
        "shift": "Reforço de deslocamentos",
        "smooth-accuracy": "Mistura, \\textit{smooth-accuracy}",
    }
    lines = []
    for r in rows("reports/experiments/cross-validation.csv"):
        if r["fold"] == "total":
            lines.append([r["folds"], cv_names[r["profile"]]]
                         + [pct(ratio(r, k)) for k in ("original", "mild", "standard")])
    (OUT / "crossvalidation.tex").write_text(table_body(lines), encoding="utf-8")

    lines = []
    for r in rows("reports/experiments/cross-validation-runs.csv"):
        if r["fold"] == "total":
            lines.append([r["runs"]] + [pct(ratio(r, k)) for k in ("original", "mild", "standard")])
    (OUT / "runs.tex").write_text(table_body(lines), encoding="utf-8")

    labels = {
        "original": "Originais",
        "rotation": "Rotação até 15°",
        "shift": "Deslocamento nos dois eixos",
        "horizontal_shift": "Deslocamento horizontal",
        "vertical_shift": "Deslocamento vertical",
        "noise": "Ruído gaussiano ou impulsivo",
        "scale": "Escala $\\pm$10\\%",
        "stroke": "Espessura do traço",
        "elastic": "Distorção elástica",
        "combined": "Perturbações combinadas",
    }
    lines = []
    with (OUT / "perturbations.csv").open("w", encoding="utf-8") as handle:
        handle.write("label,accuracy\n")
        for r in rows("reports/experiments/perturbations.csv"):
            lines.append([labels[r["perturbation"]], r["images"], pct(float(r["accuracy"])),
                          r["three_as_eight"], r["eight_as_three"]])
            handle.write(f"{{{labels[r['perturbation']]}}},{100 * float(r['accuracy']):.2f}\n")
            macros.append(macro("Stress" + r["perturbation"].title().replace("_", ""),
                                pct(float(r["accuracy"]))))
    (OUT / "stress.tex").write_text(table_body(lines), encoding="utf-8")

    lines = []
    for r in rows("reports/experiments/sweeps.csv"):
        lines.append([r["setting"].replace(".", "{,}")]
                     + [pct(float(r[f"{k}_accuracy"])) for k in ("original", "mild", "standard")])
    (OUT / "sweeps.tex").write_text(table_body(lines), encoding="utf-8")

    lines = []
    for r in rows("reports/experiments/learning-curve.csv"):
        lines.append([r["training_images"]]
                     + [pct(float(r[f"{k}_accuracy"])) for k in ("original", "mild", "standard")])
    (OUT / "learning.tex").write_text(table_body(lines), encoding="utf-8")

    macros += kaggle_tables()
    (OUT / "macros.tex").write_text("".join(macros), encoding="utf-8")
    print(f"LaTeX fragments written to {OUT}")


def kaggle_tables() -> list[str]:
    """Tables and macros of the Kaggle chapter, read from reports/kaggle/."""
    macros = []
    board = {r["model"]: r for r in rows("reports/kaggle/leaderboard.csv")}
    for key, name in (("delivered", "KaggleDelivered"), ("retrainA", "KaggleRetrain")):
        macros.append(macro(name, pct(float(board[key]["public_score"]), 1)))

    names = {
        "dataset": "\\code{dataset.csv} (treino)",
        "light": "Aumento leve (0,5)",
        "reference": "Aumento de referência (1,0)",
        "training-mix": "Mistura usada no treino",
        "training-mix-geometry-1.4": "Mistura com geometria 1,4",
        "stress-set": "Conjunto de teste simulado",
        "evalX": "\\textbf{\\code{evalX.csv} (Kaggle)}",
    }
    lines = []
    for r in rows("reports/kaggle/distribution.csv"):
        lines.append([names[r["set"]], r["images"],
                      f"$[{num(float(r['min']), 2)};\\ {num(float(r['max']), 2)}]$",
                      num(float(r["mass_mean"]), 1) + " $\\pm$ " + num(float(r["mass_std"]), 1),
                      num(float(r["centre_y_std"]), 2) + " / " + num(float(r["centre_x_std"]), 2),
                      num(float(r["radius_mean"]), 2) + " $\\pm$ " + num(float(r["radius_std"]), 2)])
        key = "".join(p.title() for p in r["set"].replace(".", "-").split("-"))
        key = "".join(c for c in key if c.isalpha())
        macros.append(macro(f"Dist{key}Shift", num(
            (float(r["centre_y_std"]) + float(r["centre_x_std"])) / 2, 2)))
        macros.append(macro(f"Dist{key}Radius", num(float(r["radius_std"]), 2)))
        macros.append(macro(f"Dist{key}Outside", pct(float(r["outside_0_1"]), 0)))
    (OUT / "kaggle-distribution.tex").write_text(table_body(lines), encoding="utf-8")

    profiles = {"mixed": "mistura", "shift-focused": "deslocamentos"}
    lines = []
    for r in rows("reports/kaggle/retraining.csv"):
        label = "Entregue" if r["model"] == "delivered" else r["model"]
        lines.append([label, profiles[r["profile"]], num(float(r["geometry"]), 2),
                      num(float(r["noise"]), 2), r["members"],
                      f"{r['dataset_correct']}/{r['images']}",
                      f"{r['stress_correct']}/{r['images']}"])
    (OUT / "kaggle-retraining.tex").write_text(table_body(lines), encoding="utf-8")

    delivered = {r["perturbation"]: r for r in rows("reports/experiments/perturbations.csv")}
    retrained = {r["perturbation"]: r for r in rows("reports/kaggle/stress-retrainA.csv")}
    labels = {
        "original": "Originais", "rotation": "Rotação", "shift": "Deslocamento nos dois eixos",
        "horizontal_shift": "Deslocamento horizontal", "vertical_shift": "Deslocamento vertical",
        "noise": "Ruído", "scale": "Escala", "stroke": "Espessura do traço",
        "elastic": "Distorção elástica", "combined": "Perturbações combinadas",
    }
    lines = []
    for key, label in labels.items():
        a, b = float(delivered[key]["accuracy"]), float(retrained[key]["accuracy"])
        diff = num(100 * (b - a), 2)
        lines.append([label, delivered[key]["images"], pct(a), pct(b),
                      f"${'+' if b > a else ''}{diff}$"])
    (OUT / "kaggle-stress.tex").write_text(table_body(lines), encoding="utf-8")

    final = rows("reports/kaggle/final.csv")[0]
    kaggle = float(final["private_score"])
    macros += [
        macro("KaggleFinal", pct(kaggle, 1)),
        macro("KaggleRank", final["final_rank"]),
        macro("KagglePublicRank", final["public_rank"]),
    ]
    holdout = properties("reports/holdout-model.properties")
    averaging = rows("reports/experiments/averaging.csv")
    mean_all = [r for r in averaging if r["profile"] != "single"]
    retraining = {r["model"]: r for r in rows("reports/kaggle/retraining.csv")}
    simulated = int(retraining["delivered"]["stress_correct"]) / int(
        retraining["delivered"]["images"])
    estimates = [
        ("Modelo de avaliação", "200 originais reservados",
         float(holdout["validation.original_percent"]) / 100),
        ("Modelo de avaliação", "perturbações leves",
         float(holdout["validation.mild_percent"]) / 100),
        ("Modelo de avaliação", "perturbações de referência",
         float(holdout["validation.standard_percent"]) / 100),
        ("Validação cruzada, média de 16", "originais", pooled(mean_all, "original")),
        ("Validação cruzada, média de 16", "perturbações leves", pooled(mean_all, "mild")),
        ("Validação cruzada, média de 16", "perturbações de referência",
         pooled(mean_all, "standard")),
        ("Auditoria por perturbação", "perturbações combinadas",
         float(delivered["combined"]["accuracy"])),
        ("Modelo entregue", "conjunto de teste simulado", simulated),
    ]
    lines = []
    for source, scenario, value in estimates:
        diff = 100 * (value - kaggle)
        lines.append([source, scenario, pct(value), f"${'+' if diff > 0 else ''}{num(diff, 1)}$"])
    public = float(board["delivered"]["public_score"])
    lines.append(["Kaggle, modelo entregue", "parte pública do \\code{evalX.csv}", pct(public, 1),
                  f"${num(100 * (public - kaggle), 1)}$"])
    lines.append(["\\textbf{Kaggle, resultado final}", "\\textbf{parte privada do \\code{evalX.csv}}",
                  f"\\textbf{{{pct(kaggle, 1)}}}", "---"])
    (OUT / "kaggle-estimates.tex").write_text(table_body(lines), encoding="utf-8")
    macros.append(macro("KaggleSimulated", pct(simulated, 1)))

    return macros


if __name__ == "__main__":
    main()
