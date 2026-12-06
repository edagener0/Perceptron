"""Generate the final Problem 4 report from the checked-in training results."""

import csv
from math import log10
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, PolyLine, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "report/relatorio.pdf"
DARK = colors.HexColor("#13283B")
TEXT = colors.HexColor("#223344")
MUTED = colors.HexColor("#435B70")
TEAL = colors.HexColor("#066F78")
PURPLE = colors.HexColor("#634884")
RULE = colors.HexColor("#D7E2EA")
PALE = colors.HexColor("#F2F6F9")
WIDTH = 467

STYLES = {
    "title": ParagraphStyle(
        "Title", fontName="Helvetica-Bold", fontSize=30, leading=36,
        textColor=DARK, spaceAfter=12, alignment=TA_LEFT,
    ),
    "heading": ParagraphStyle(
        "Heading", fontName="Helvetica-Bold", fontSize=21, leading=25,
        textColor=DARK, spaceAfter=12,
    ),
    "subhead": ParagraphStyle(
        "Subhead", fontName="Helvetica-Bold", fontSize=13, leading=17,
        textColor=DARK, spaceBefore=12, spaceAfter=5, keepWithNext=True,
    ),
    "body": ParagraphStyle(
        "Body", fontName="Helvetica", fontSize=10.5, leading=14,
        textColor=TEXT, spaceAfter=7,
    ),
    "caption": ParagraphStyle(
        "Caption", fontName="Helvetica", fontSize=9, leading=12,
        textColor=MUTED, spaceBefore=6, spaceAfter=9,
    ),
}


def paragraph(text: str, kind: str = "body") -> Paragraph:
    return Paragraph(text, STYLES[kind])


def rows(path: str) -> list[dict[str, str]]:
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def decimal(value: str | float, digits: int) -> str:
    return f"{float(value):.{digits}f}".replace(".", ",")


def percent(value: str | float) -> str:
    return decimal(float(value) * 100, 2) + "%"


def table(values: list[list[str]], widths: list[int]) -> Table:
    col_widths = [width * WIDTH / sum(widths) for width in widths]
    grid = Table(values, colWidths=col_widths, hAlign="LEFT", repeatRows=1)
    grid.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), DARK),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("TEXTCOLOR", (0, 1), (-1, -1), TEXT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PALE, colors.white]),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, RULE),
    ]))
    return grid


def mse_chart(history: list[dict[str, str]], best_epoch: int) -> Drawing:
    chart = Drawing(WIDTH, 202)
    left, right, bottom, top = 43, WIDTH - 14, 43, 164
    last_epoch = int(history[-1]["epoch"])
    low, high = log10(0.05), log10(0.30)

    def x_pos(epoch: int) -> float:
        return left + epoch / last_epoch * (right - left)

    def y_pos(mse: float) -> float:
        return bottom + (log10(mse) - low) / (high - low) * (top - bottom)

    for level in (0.05, 0.075, 0.10, 0.15, 0.20, 0.25):
        y = y_pos(level)
        chart.add(Line(left, y, right, y, strokeColor=RULE, strokeWidth=0.6))
        chart.add(String(
            left - 6, y - 3, decimal(level, 3 if level == 0.075 else 2),
            textAnchor="end", fontName="Helvetica", fontSize=8, fillColor=MUTED,
        ))
    for epoch in range(0, last_epoch + 1, 10):
        x = x_pos(epoch)
        chart.add(Line(x, bottom, x, bottom - 4, strokeColor=MUTED, strokeWidth=0.6))
        chart.add(String(x, bottom - 15, str(epoch), textAnchor="middle", fontName="Helvetica",
                         fontSize=8, fillColor=MUTED))
    chart.add(Line(left, bottom, right, bottom, strokeColor=MUTED, strokeWidth=0.7))
    chart.add(Line(left, bottom, left, top, strokeColor=MUTED, strokeWidth=0.7))
    chart.add(String((left + right) / 2, 9, "Época", textAnchor="middle", fontName="Helvetica",
                     fontSize=9, fillColor=MUTED))
    chart.add(String(left, top + 8, "MSE (escala logarítmica)", fontName="Helvetica",
                     fontSize=9, fillColor=MUTED))
    chart.add(Line(x_pos(best_epoch), bottom, x_pos(best_epoch), top, strokeColor=MUTED,
                   strokeWidth=0.8, strokeDashArray=[4, 3]))
    chart.add(String(x_pos(best_epoch) - 5, top - 8, f"Época {best_epoch}", textAnchor="end",
                     fontName="Helvetica", fontSize=8, fillColor=MUTED))
    series = (
        ("train_mse", "Treino", TEAL, 250),
        ("validation_mse", "Validação", PURPLE, 344),
    )
    for key, label, colour, legend_x in series:
        points = [(x_pos(int(row["epoch"])), y_pos(float(row[key]))) for row in history]
        chart.add(PolyLine(points, strokeColor=colour, strokeWidth=1.6))
        chart.add(Line(legend_x, 189, legend_x + 18, 189, strokeColor=colour, strokeWidth=1.8))
        chart.add(String(legend_x + 23, 186, label, fontName="Helvetica", fontSize=9,
                         fillColor=TEXT))
    return chart


def footer(canvas, document) -> None:
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.line(58, 49, A4[0] - 58, 49)
    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(58, 34, "Universidade do Algarve  |  IA 2026/27  |  PL1-G08")
    canvas.drawRightString(A4[0] - 58, 34, str(document.page))
    canvas.restoreState()


def generate() -> None:
    history = rows("reports/raw-history.csv")
    runs = rows("reports/raw-runs.csv")
    comparison = rows("reports/experiments/raw.csv")
    cross_validation = rows("reports/experiments/cross-validation.csv")
    loss_comparison = rows("reports/experiments/loss-comparison.csv")
    repeated = {
        row["runs"]: row
        for row in rows("reports/experiments/cross-validation-runs.csv")
        if row["fold"] == "total"
    }
    stress = rows("reports/experiments/perturbations.csv")
    paired_stress = rows("reports/experiments/paired-stress.csv")
    holdout = (ROOT / "models/model-holdout.properties").read_text(encoding="utf-8").splitlines()
    metrics = dict(line.split("=", 1) for line in holdout if line.startswith("validation."))
    averaging = rows("reports/experiments/averaging.csv")
    extended = next(row for row in comparison if row["profile"] == "extended")
    first = min(runs, key=lambda row: float(row["validation_mse"]))
    best_epoch = int(first["best_epoch"])
    member_mse = [float(row["validation_mse"]) for row in runs]
    member_epochs = [int(row["best_epoch"]) for row in runs]
    result_table = [["Treino", "Originais", "Pert. leves", "Pert. padrão", "MSE padrão"]]
    names = {
        "baseline": "Sem aumento",
        "standard": "Aumento padrão",
        "selected": "Fixo anterior",
        "extended": "Fixo prolongado",
        "mixed": "Mistura",
        "shift-focused": "Reforço desloc.",
        "mse": "Mistura, perda MSE",
    }
    for row in comparison:
        result_table.append([
            names[row["profile"]], percent(row["original_accuracy"]),
            percent(row["mild_accuracy"]), percent(row["augmented_accuracy"]),
            decimal(row["validation_mse"], 5),
        ])
    member_accuracy = [float(row["validation_accuracy"]) for row in runs]
    run_table = [
        ["Membros", "Melhor época", "MSE validação", "Exatidão validação"],
        [
            str(len(runs)),
            f"{min(member_epochs)} a {max(member_epochs)} "
            f"(média {decimal(sum(member_epochs) / len(runs), 1)})",
            f"{decimal(min(member_mse), 4)} a {decimal(max(member_mse), 4)}",
            f"{percent(min(member_accuracy))} a {percent(max(member_accuracy))}",
        ],
    ]

    def averaging_score(profile: str, scenario: str) -> str:
        results = [row for row in averaging if row["profile"] == profile]
        return percent(sum(int(row[f"{scenario}_correct"]) for row in results)
                       / sum(int(row[f"{scenario}_count"]) for row in results))

    averaging_table = [["Receita por grupo", "Originais", "Pert. leves", "Pert. padrão"]]
    for profile, label in (("single", "Um perceptrão"), ("average-16", "Média de 16 perceptrões")):
        averaging_table.append([
            label, *(averaging_score(profile, kind) for kind in ("original", "mild", "standard")),
        ])

    validation_table = [["Grupos", "Receita", "Originais", "Pert. leves", "Pert. padrão"]]
    cross_validation_names = {
        "mixed": "Mistura, entropia cruzada",
        "mse": "Mistura, perda quadrática",
        "gentle": "Aumento fixo a 0,55",
        "lighter-average": "Fixo, média móvel 0,994",
        "shift": "Reforço de deslocamento",
        "smooth-accuracy": "Mistura, perda suave",
    }
    for row in cross_validation:
        if row["fold"] == "total":
            validation_table.append([
                row["folds"], cross_validation_names[row["profile"]],
                *(percent(int(row[f"{kind}_correct"]) / int(row[f"{kind}_count"]))
                  for kind in ("original", "mild", "standard")),
            ])

    def average_loss_score(profile: str, scenario: str) -> str:
        results = [row for row in loss_comparison if row["profile"] == profile]
        return percent(sum(int(row[f"{scenario}_correct"]) for row in results)
                       / sum(int(row[f"{scenario}_count"]) for row in results))

    scenarios = {
        "original": "Originais",
        "rotation": "Rotação",
        "shift": "Deslocamento em dois eixos",
        "horizontal_shift": "Deslocamento horizontal",
        "vertical_shift": "Deslocamento vertical",
        "noise": "Ruído",
        "scale": "Escala",
        "stroke": "Espessura",
        "elastic": "Distorção elástica",
        "combined": "Perturbações combinadas",
    }
    stress_table = [["Cenário", "Imagens", "Exatidão", "3 como 8", "8 como 3"]]
    for row in stress:
        stress_table.append([
            scenarios[row["perturbation"]], row["images"], percent(row["accuracy"]),
            row["three_as_eight"], row["eight_as_three"],
        ])
    shift_scores = {}
    for profile in ("mixed", "shift-focused"):
        shifts = [row for row in paired_stress
                  if row["profile"] == profile and row["perturbation"] == "shift"]
        shift_scores[profile] = percent(
            sum(int(row["correct"]) for row in shifts) / sum(int(row["images"]) for row in shifts)
        )

    story = [
        paragraph("Inteligência Artificial 2026/27 • Universidade do Algarve", "caption"),
        paragraph("Problema 4<br/>Perceptrão 3 ou 8", "title"),
        paragraph("Relatório do trabalho prático · Grupo PL1-G08 · Dezembro de 2026"),
        Spacer(1, 9),
        table([
            ["Número", "Elemento do grupo"],
            ["a86010", "Martim Neves"],
            ["a88506", "Beatriz Alexandre"],
            ["a61845", "Mariana Afonso"],
        ], [100, 379]),
        paragraph("Resumo", "subhead"),
        paragraph(
            "Implementámos em Java um perceptrão com uma unidade sigmoide para reconhecer os "
            "dígitos manuscritos 3 e 8. O classificador usa os 400 píxeis brutos e 401 pesos "
            "incluindo o viés, sem qualquer pré-processamento: cada valor entra tal como está "
            "no CSV. O modelo entregue é a média dos pesos de 64 perceptrões treinados com "
            "aumento de dados, cada um com a sua divisão treino/validação das 1 000 imagens e a "
            "sua paragem antecipada; a média continua a ser uma única unidade sigmoide. "
            "Com a mesma receita e 200 originais nunca vistos no treino, a exatidão foi "
            f"{decimal(metrics['validation.original_percent'], 2)}% nos originais, "
            f"{decimal(metrics['validation.mild_percent'], 2)}% com perturbações leves e "
            f"{decimal(metrics['validation.standard_percent'], 2)}% à intensidade padrão."
        ),
        paragraph("Problema e dados", "subhead"),
        paragraph(
            "O conjunto fornecido contém 1 000 imagens em tons de cinzento, 500 por classe. "
            "Cada linha de <font name='Courier'>dataset.csv</font> contém os 400 valores de "
            "uma imagem de 20 × 20 píxeis. A leitura valida a dimensão e os valores finitos "
            "e preserva todos os valores e a ordem original. "
            "A etiqueta de <font name='Courier'>labels.csv</font> é codificada como 0 para o "
            "dígito 3 e 1 para o dígito 8. Os dados são uma versão simplificada do MNIST [1, 2]."
        ),
        paragraph("Unidade de decisão", "subhead"),
        paragraph(
            "A entrada constante é x<sub>0</sub> = 1. Para os 400 píxeis restantes, a soma "
            "ponderada é z = w<sub>0</sub> + w<sub>1</sub>x<sub>1</sub> + … + "
            "w<sub>400</sub>x<sub>400</sub>. A saída g(z) = 1/(1 + exp(-z)) é calculada "
            "com dois ramos numericamente estáveis. A regra devolve 1 quando g(z) &gt; 0,5 "
            "e 0 nos restantes casos."
        ),
        paragraph("Formato de avaliação", "subhead"),
        paragraph(
            "O programa lê <font name='Courier'>evalX.csv</font> e escreve o cabeçalho "
            "<font name='Courier'>id,label</font>. O identificador começa em 0 e acompanha "
            "a ordem das linhas. A etiqueta é um inteiro, 0 ou 1. A métrica do Kaggle é "
            "a exatidão. O número de pesos é o critério de desempate indicado no enunciado [1]."
        ),
        PageBreak(),
        paragraph("Algoritmo e opções de design", "heading"),
        paragraph(
            "O perceptrão recebe diretamente os 400 valores de cada imagem. A previsão usa "
            "uma soma ponderada de custo linear no número de píxeis seguida da sigmoide. "
            "As únicas transformações de imagem do projeto geram variantes sintéticas para "
            "treino e para medir a robustez em validação."
        ),
        paragraph("Treino e seleção", "subhead"),
        paragraph(
            "Cada perceptrão treinado (membro) usa uma divisão estratificada própria: 90% das "
            "imagens para ajustar os pesos e 10% para a paragem antecipada. A cada época, o "
            "gerador cria quatro variantes por imagem de treino. As perturbações incluem "
            "alterações de geometria, espessura e ruído, bem como distorção elástica [3]. "
            "Os conjuntos fixos de monitorização contêm os originais das respetivas "
            "divisões e dez variantes por imagem."
        ),
        table([
            ["Hiperparâmetro", "Valor"],
            ["Perda de treino e critério de seleção", "Perda suave e MSE de validação"],
            ["Taxa de aprendizagem e mini-lote", "0,03 e 16 exemplos"],
            ["Momentum e regularização L2", "0,9 e 0,0003"],
            ["Retenção na média dos pesos", "0,99 por mini-lote"],
            ["Aquecimento da taxa de aprendizagem", "linear nas primeiras 250 atualizações"],
            ["Intervalo inicial dos pesos", "[-0,01, 0,01], distribuição uniforme"],
            ["Limite e paciência", "70 épocas e 15 épocas"],
            ["Melhoria mínima contabilizada", "0,000001 no MSE"],
            ["Intensidade de geometria e ruído", "0,82 e 0,75"],
            ["Perfil de aumento", "25% leve, 40% configurado, 35% padrão"],
            ["Membros da média", "64, sementes 1 a 64, divisões 90/10"],
        ], [253, 226]),
        Spacer(1, 8),
        paragraph(
            "A perda <font name='Courier'>smooth-accuracy</font> aproxima o erro 0–1 com "
            "a função g(-4sz), com s = 2t - 1 [7]. Os maiores ajustes concentram-se perto "
            "da fronteira de decisão."
        ),
        paragraph(
            "Após cada mini-lote, a média móvel retém 99% da média anterior e incorpora 1% "
            "dos pesos atuais. As métricas por época usam essa média. A paragem antecipada "
            "acompanha o MSE de validação de cada membro [4]."
        ),
        paragraph(
            "Sem aquecimento, alguns membros saturavam a sigmoide numa só classe nas primeiras "
            "épocas (MSE perto de 0,47) e só recuperavam algumas épocas depois: o sinal da "
            "perda suave chega a ser o dobro do da entropia cruzada e o momentum amplifica o "
            "primeiro passo. A taxa de aprendizagem passou a crescer linearmente durante as "
            "primeiras 250 atualizações, cerca de uma época. A exatidão em validação cruzada "
            "ficou igual e as curvas deixaram de ter esse colapso inicial."
        ),
        paragraph("Média de pesos de vários perceptrões", "subhead"),
        paragraph(
            "Como a saída só depende dos pesos através de z = w · x, a média dos pesos de "
            "vários perceptrões é outra vez um perceptrão com 401 pesos: na previsão não há "
            "nenhuma diferença face a um perceptrão treinado uma única vez. A média reduz a "
            "variância causada pela inicialização, pelas variantes aleatórias e pela época "
            "escolhida na paragem antecipada [8]. Como cada membro reserva uma parte diferente "
            "das imagens, todas as 1 000 imagens contribuem para os pesos entregues, sem que "
            "nenhum membro perca a sua validação. O mesmo treino com 20% dos originais "
            "reservados (<font name='Courier'>make train-holdout</font>) mede os pesos em "
            "imagens que nenhum membro viu."
        ),
        paragraph("Pesquisa prolongada", "subhead"),
        paragraph(
            "A pesquisa alterna a configuração selecionada, uma taxa de aprendizagem menor "
            "e um treino com aumento padrão e maior L2. Cada tentativa pode parar entre épocas. "
            "Quando melhora o MSE na validação fixa, a aplicação substitui atomicamente "
            "um ficheiro que contém os pesos e as percentagens desses mesmos pesos."
        ),
        PageBreak(),
        paragraph("Resultados e discussão", "heading"),
        paragraph(
            f"O membro com menor MSE de validação (semente <b>{first['seed']}</b>) guardou os "
            "pesos da época "
            f"<b>{best_epoch}</b>, com MSE de treino <b>{decimal(first['train_mse'], 6)}</b> e "
            f"MSE de validação <b>{decimal(first['validation_mse'], 6)}</b>. A Figura 1 "
            "mostra a evolução do MSE desse membro, o melhor caso; os restantes têm curvas "
            "semelhantes."
        ),
        mse_chart(history, best_epoch),
        paragraph(
            "Figura 1. Evolução do MSE de treino e validação do membro com menor MSE de "
            "validação. A validação fica abaixo do treino porque este membro foi escolhido "
            "precisamente pela sua validação de 100 originais, a mais fácil das 64. "
            "A época 0 mostra os pesos antes da primeira atualização. A linha tracejada "
            "marca a época dos pesos guardados.",
            "caption",
        ),
        table(run_table, [70, 140, 120, 140]),
        paragraph(
            "Tabela 1. Intervalo de valores dos 64 membros do modelo entregue, cada um "
            "medido na sua própria validação.",
            "caption",
        ),
        table(result_table, [108, 80, 90, 106, 95]),
        paragraph(
            "Tabela 2. Médias das cinco divisões 80/20 com sementes 70 a 74. Nas duas colunas "
            "de perturbações, cada divisão inclui 200 originais e 2 000 variantes. "
            "As intensidades leve e padrão são 0,5 e 1,0, respetivamente.",
            "caption",
        ),
        paragraph(
            "Com a receita de entrega e os 200 originais reservados, a exatidão foi "
            f"{decimal(metrics['validation.original_percent'], 2)}% nos originais, "
            f"{decimal(metrics['validation.mild_percent'], 2)}% sob perturbações leves e "
            f"{decimal(metrics['validation.standard_percent'], 2)}% sob perturbações padrão. "
            "Prolongar o perfil fixo de 70 para 180 épocas deu "
            f"{percent(extended['mild_accuracy'])} no cenário leve."
        ),
        PageBreak(),
        paragraph("Validação com grupos de teste disjuntos", "heading"),
        paragraph(
            "Os ensaios da Tabela 2 permitem repetir as mesmas divisões e comparar configurações. "
            "Para testar a generalização sem usar o teste para escolher a época, distribuímos "
            "os 1 000 originais por grupos de teste disjuntos. Em cada ensaio, 90% dos originais "
            "dos restantes grupos servem para ajustar os pesos e 10% para paragem antecipada. "
            "As variantes sintéticas de teste são geradas depois da divisão."
        ),
        table(validation_table, [48, 147, 87, 94, 103]),
        paragraph(
            "Tabela 3. Exatidão agregada nas divisões de sementes 201 (cinco grupos) e 202 "
            "(dez grupos). Em cada cenário de perturbação há dez cópias por original de teste "
            "e um total de 11 000 exemplos, contando também os originais.",
            "caption",
        ),
        paragraph("Seleção da perda de treino", "subhead"),
        paragraph(
            "Em quatro atribuições de cinco grupos, a perda suave passou de "
            f"{average_loss_score('mse', 'mild')} para "
            f"{average_loss_score('smooth-accuracy', 'mild')} no cenário leve e de "
            f"{average_loss_score('mse', 'standard')} para "
            f"{average_loss_score('smooth-accuracy', 'standard')} no cenário padrão face à "
            "perda quadrática. A perda suave foi escolhida para a entrega."
        ),
        paragraph("Média de pesos", "subhead"),
        table(averaging_table, [180, 95, 95, 95]),
        paragraph(
            "Tabela 4. Um perceptrão por grupo contra a média de 16, nas mesmas quatro "
            "atribuições de cinco grupos (sementes 201 a 204) e com perda suave. Cada membro "
            "da média usa uma divisão interna 90/10 diferente.",
            "caption",
        ),
        paragraph(
            "A média melhorou os originais e as perturbações leves nas quatro atribuições e as "
            "perturbações padrão em três delas. Com 30 membros o resultado foi igual ao "
            "de 10, pelo que 64 membros chegam para estabilizar os pesos. Varrimentos de "
            "cópias por época (4 a 16), épocas (até 200), L2, taxa de aprendizagem, média "
            "móvel, intensidade do aumento e dureza da perda suave ficaram todos dentro de "
            "±0,2 pontos percentuais, a variação entre atribuições. Estes resultados indicam "
            "que o perceptrão sobre píxeis brutos está perto do limite da sua fronteira linear."
        ),
        paragraph(
            "Os ensaios com espelhamento, maior peso para estilos difíceis, mistura de previsões "
            "de treino e verificação com outras intensidades deram ganhos pequenos ou trocaram "
            "exatidão entre cenários. O treino de entrega usa o conjunto de dados fornecido "
            "e variantes sintéticas, seguindo a arquitetura de uma unidade sigmoide."
        ),
        paragraph(
            "<font name='Courier'>make cross-validate ARGS='--split-seed 201 --train-fraction 0.9'</font>"
        ),
        paragraph(
            "A opção <font name='Courier'>--runs</font> testa várias sementes em cada grupo e "
            "escolhe a de menor MSE interno. No ensaio anterior com perda quadrática e dez grupos, "
            "com uma, três e sete sementes, "
            "os totais nas perturbações leves foram "
            f"{repeated['1']['mild_correct']}, {repeated['3']['mild_correct']} e "
            f"{repeated['7']['mild_correct']} acertos em 11 000, respetivamente."
        ),
        PageBreak(),
        paragraph("Robustez por tipo de perturbação", "heading"),
        paragraph(
            "A auditoria deu ao perceptrão os 200 originais reservados e 2 400 cópias "
            "sintéticas novas em cada cenário. A rotação varia até 15° e o deslocamento "
            "até 1,5 px por eixo. A avaliação usa o limiar de 0,5 e conta os erros de "
            "cada classe em separado."
        ),
        table(stress_table, [193, 72, 81, 65, 68]),
        paragraph(
            "Tabela 5. Auditoria do modelo de avaliação (receita de entrega com os 200 "
            "originais da divisão de semente 42 reservados). A linha de perturbações "
            "combinadas usa apenas cópias e uma semente distinta da monitorização da "
            "Tabela 2.", "caption",
        ),
        paragraph(
            "Ao aumentar a intensidade combinada do gerador para 1,5 e 2,0, o modelo de "
            "avaliação obteve 77,50% e 66,85% respetivamente. Cada valor agrega 6 000 cópias dos "
            "mesmos 200 originais. A opção <font name='Courier'>--combined-intensity</font> "
            "controla esta simulação."
        ),
        paragraph("Treino focado em deslocamentos", "subhead"),
        paragraph(
            "O perfil <font name='Courier'>shift-focused</font> dedica 60% das variantes "
            "de treino a deslocar o dígito. Nos ensaios com entropia cruzada, a exatidão sob deslocamento "
            f"em dois eixos passou de {shift_scores['mixed']} para {shift_scores['shift-focused']}. "
            "A média no cenário leve desceu de 94,84% para 94,44%."
        ),
        paragraph("Outros ensaios", "subhead"),
        paragraph(
            "Aumentar de quatro para doze cópias por original em cada época, selecionar "
            "variantes com menor margem e penalizar diferenças entre pesos vizinhos "
            "não trouxe uma melhoria consistente. Também testámos desenhos procedurais e "
            "novas rasterizações de trajetórias reais de caneta de Pen-Based Digits [5] "
            "e UJI Pen Characters [6]. Estas fontes foram usadas em ensaios de diagnóstico. "
            "Os pesos entregues foram obtidos com os dados do enunciado e cópias sintéticas."
        ),
        paragraph(
            "Em seis divisões adicionais, aumentar de 800 para 900 originais de treino "
            "mantendo as mesmas 100 imagens de validação por divisão subiu a média de "
            "87,36% para 87,67% no cenário padrão. A média no cenário leve passou de "
            "94,62% para 94,59%."
        ),
        paragraph(
            "<font name='Courier'>make stress ARGS='--copies 12'</font> reproduz a auditoria. "
            "<font name='Courier'>make experiment</font> repete a comparação emparelhada."
        ),
        PageBreak(),
        paragraph("Testes, código e conclusões", "heading"),
        paragraph("Testes unitários e de integração", "subhead"),
        paragraph(
            "A execução local com JUnit obteve 128 testes bem-sucedidos (126 unitários e 2 de "
            "integração), com 100% de cobertura JaCoCo das 47 classes. A suite verifica a "
            "leitura e escrita CSV, a codificação de etiquetas, a sigmoide, as métricas, as "
            "perturbações, a média móvel e a seleção dos pesos. Há testes para a preservação "
            "dos valores brutos, a seleção do perfil de aumento, o relatório por perturbação "
            "a retoma do melhor checkpoint e a média de pesos dos membros. "
            "Os testes de integração exercitam treino, gravação, carregamento "
            "e previsão nos dados fornecidos."
        ),
        paragraph("Código, Javadoc e reprodução", "subhead"),
        paragraph(
            "O pacote inclui código, testes e Javadoc para Java 21. "
            "<font name='Courier'>make train</font> reproduz o treino final, "
            "<font name='Courier'>make train-holdout</font> o modelo de avaliação e "
            "<font name='Courier'>make experiment</font> reproduz a comparação. "
            "Os registos estão em <font name='Courier'>reports/</font>."
        ),
        paragraph(
            "<font name='Courier'>java -jar perceptron.jar predict --input evalX.csv</font>"
        ),
        paragraph(
            "Em Docker, <font name='Courier'>make docker-train</font> inicia a pesquisa, "
            "<font name='Courier'>make docker-status</font> mostra os resultados e "
            "<font name='Courier'>make docker-export</font> copia o ficheiro utilizável "
            "pelo comando de previsão. O volume mantém o melhor checkpoint entre execuções."
        ),
        paragraph("Conclusões", "subhead"),
        paragraph(
            "O aumento de dados melhorou a robustez local. A mistura deu um ganho pequeno "
            "face à intensidade fixa anterior, e a média de pesos de vários perceptrões deu "
            "um ganho pequeno mas consistente nos originais, aproveitando as 1 000 imagens. "
            "Os restantes hiperparâmetros já não alteram o resultado de forma mensurável. "
            "Uma experiência de diagnóstico com um "
            "classificador RBF sobre os mesmos píxeis e divisões atingiu 98,48% no cenário "
            "leve e 97,35% no padrão. Este resultado ajuda a medir o efeito da fronteira "
            "linear imposta pelo perceptrão. A exatidão oficial será medida no Kaggle."
        ),
        paragraph("Referências bibliográficas e ferramentas de IA", "subhead"),
        paragraph(
            "[1] Universidade do Algarve. <i>Problem 4: Perceptron 3 or 8</i>. "
            "Inteligência Artificial 2026/27. Enunciado e dados fornecidos."
        ),
        paragraph(
            "[2] LeCun, Y., Bottou, L., Bengio, Y. e Haffner, P. (1998). "
            "Gradient-Based Learning Applied to Document Recognition. <i>Proceedings of "
            "the IEEE</i>, 86(11), 2278–2324. DOI 10.1109/5.726791."
        ),
        paragraph(
            "[3] Simard, P. Y., Steinkraus, D. e Platt, J. C. (2003). Best Practices for "
            "Convolutional Neural Networks Applied to Visual Document Analysis. "
            "<i>ICDAR</i>. DOI 10.1109/ICDAR.2003.1227801."
        ),
        paragraph(
            "[4] Prechelt, L. (1998). Automatic early stopping using cross validation. "
            "<i>Neural Networks</i>, 11(4), 761–767. DOI 10.1016/S0893-6080(98)00010-0."
        ),
        paragraph(
            "[5] Alpaydin, E. e Alimoglu, F. (1996). Pen-Based Recognition of Handwritten Digits. "
            "UCI Machine Learning Repository. DOI 10.24432/C5MG6K."
        ),
        paragraph(
            "[6] Prat, F. et al. (2008). UJI Pen Characters (Version 2). "
            "UCI Machine Learning Repository. DOI 10.24432/C5FG8S."
        ),
        paragraph(
            "[7] Nguyen, T. e Sanner, S. (2013). Algorithms for Direct 0–1 Loss Optimization "
            "in Binary Classification. <i>ICML</i>, PMLR 28(3), 1085–1093."
        ),
        paragraph(
            "[8] Polyak, B. T. e Juditsky, A. B. (1992). Acceleration of Stochastic "
            "Approximation by Averaging. <i>SIAM Journal on Control and Optimization</i>, "
            "30(4), 838–855. DOI 10.1137/0330046."
        ),
        paragraph(
            "O projeto de partida regista o uso do Claude Code (Anthropic). A revisão usou "
            "o Codex (OpenAI) para trabalhar com píxeis brutos, testar configurações, "
            "implementar a exportação de checkpoints e atualizar o relatório. O Claude Code "
            "foi usado de novo para testar mais configurações, implementar a média de pesos "
            "e atualizar o relatório."
        ),
    ]
    document = SimpleDocTemplate(
        str(OUTPUT), pagesize=A4, leftMargin=58, rightMargin=58, topMargin=46,
        bottomMargin=65, title="Problema 4 — Perceptrão 3 ou 8",
        author="Grupo PL1-G08 — Universidade do Algarve",
    )
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    print(OUTPUT)


if __name__ == "__main__":
    generate()
