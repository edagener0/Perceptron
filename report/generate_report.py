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
        textColor=DARK, spaceBefore=13, spaceAfter=6, keepWithNext=True,
    ),
    "body": ParagraphStyle(
        "Body", fontName="Helvetica", fontSize=10.5, leading=15,
        textColor=TEXT, spaceAfter=8,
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


def percent(value: str) -> str:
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
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, RULE),
    ]))
    return grid


def mse_chart(history: list[dict[str, str]], best_epoch: int) -> Drawing:
    chart = Drawing(WIDTH, 258)
    left, right, bottom, top = 43, WIDTH - 14, 43, 220
    last_epoch = int(history[-1]["epoch"])
    low, high = log10(0.005), log10(0.30)

    def x_pos(epoch: int) -> float:
        return left + epoch / last_epoch * (right - left)

    def y_pos(mse: float) -> float:
        return bottom + (log10(mse) - low) / (high - low) * (top - bottom)

    for level in (0.005, 0.01, 0.02, 0.05, 0.1, 0.25):
        y = y_pos(level)
        chart.add(Line(left, y, right, y, strokeColor=RULE, strokeWidth=0.6))
        chart.add(String(
            left - 6, y - 3, decimal(level, 3 if level < 0.01 else 2),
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
        chart.add(Line(legend_x, 245, legend_x + 18, 245, strokeColor=colour, strokeWidth=1.8))
        chart.add(String(legend_x + 23, 242, label, fontName="Helvetica", fontSize=9,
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
    history = rows("reports/shape-history.csv")
    runs = rows("reports/shape-runs.csv")
    comparison = rows("reports/experiments/shape.csv")
    best = min(runs, key=lambda row: float(row["validation_mse"]))
    best_epoch = int(best["best_epoch"])
    result_table = [["Entradas", "Originais", "Pert. leves", "Pert. padrão", "MSE padrão"]]
    names = {"none": "Píxeis", "shape-grid": "Grelha fixa"}
    for row in comparison:
        result_table.append([
            names[row["pipeline"]], percent(row["original_accuracy"]),
            percent(row["mild_accuracy"]), percent(row["augmented_accuracy"]),
            decimal(row["validation_mse"], 5),
        ])
    run_table = [["Semente", "Época", "MSE treino", "MSE validação", "Exatidão"]]
    for row in runs:
        run_table.append([
            row["seed"], row["best_epoch"], decimal(row["train_mse"], 6),
            decimal(row["validation_mse"], 6), percent(row["validation_accuracy"]),
        ])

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
            "dígitos manuscritos 3 e 8. O classificador usa 219 pesos, incluindo o viés. "
            "Os descritores são medidos na grelha original, com coordenadas fixas. Em cinco "
            "divisões 80/20, a exatidão média foi de 99,23% com perturbações leves e de 98,59% "
            "com perturbações padrão do gerador local."
        ),
        paragraph("Problema e dados", "subhead"),
        paragraph(
            "O conjunto fornecido contém 1 000 imagens em tons de cinzento, 500 por classe. "
            "Cada linha de <font name='Courier'>dataset.csv</font> contém os 400 valores de "
            "uma imagem de 20 × 20 píxeis. Os valores são limitados ao intervalo [0, 1]. "
            "A etiqueta de <font name='Courier'>labels.csv</font> é codificada como 0 para o "
            "dígito 3 e 1 para o dígito 8. Os dados são uma versão simplificada do MNIST [1, 2]."
        ),
        paragraph("Unidade de decisão", "subhead"),
        paragraph(
            "A entrada constante é x<sub>0</sub> = 1. Para as 218 entradas restantes, a soma "
            "ponderada é z = w<sub>0</sub> + w<sub>1</sub>x<sub>1</sub> + … + "
            "w<sub>218</sub>x<sub>218</sub>. A saída g(z) = 1/(1 + exp(-z)) é calculada "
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
            "O modo <font name='Courier'>shape-grid</font> aplica um desfoque gaussiano "
            "ligeiro (desvio padrão de 0,6 píxeis) na grelha de 20 × 20 e calcula três "
            "grupos de descritores. "
            "As células são fixas para todas as imagens. Os dados de previsão conservam a "
            "posição, orientação e escala recebidas."
        ),
        table([
            ["Grupo", "Entradas", "Medidas"],
            ["Contorno e cavidades", "66", "22 medidas em cada um de três limiares"],
            ["Gradientes globais", "8", "Histograma de orientações na imagem"],
            ["Gradientes e intensidade", "144", "16 células fixas, com 9 medidas cada"],
        ], [160, 66, 253]),
        Spacer(1, 8),
        paragraph(
            "Os limiares 0,25, 0,45 e 0,65 separam o traço do fundo para medir o contorno "
            "em três faixas horizontais fixas. O preenchimento do fundo por vizinhança "
            "de quatro píxeis identifica cavidades. A segunda contagem mede cavidades "
            "após ligar pequenas falhas no traço. A contribuição de cada gradiente às "
            "células vizinhas é determinada pela coordenada original do píxel."
        ),
        paragraph("Treino e seleção", "subhead"),
        paragraph(
            "A divisão estratificada reserva 200 imagens para validação e 800 para treino, "
            "com a semente 42. A cada época, o gerador cria duas variantes por imagem "
            "de treino. As perturbações incluem alterações de geometria, espessura e ruído, "
            "bem como distorção elástica [3]. Cada época percorre 2 400 exemplos. "
            "Os conjuntos fixos de monitorização contêm os originais das respetivas "
            "divisões e dez variantes por imagem."
        ),
        table([
            ["Hiperparâmetro", "Valor"],
            ["Perda de treino e critério de seleção", "Entropia cruzada e MSE de validação"],
            ["Taxa de aprendizagem e mini-lote", "0,08 e 16 exemplos"],
            ["Momentum e regularização L2", "0,9 e 0,0001"],
            ["Intervalo inicial dos pesos", "[-0,01, 0,01], distribuição uniforme"],
            ["Limite e paciência", "70 épocas e 15 épocas"],
            ["Melhoria mínima contabilizada", "0,000001 no MSE"],
            ["Intensidade de geometria e ruído", "1,0 para ambos"],
            ["Sementes de treino", "1, 2 e 3"],
        ], [253, 226]),
        Spacer(1, 8),
        paragraph(
            "A paragem antecipada acompanha o MSE de validação [4]. São guardados os pesos "
            "da melhor época e, entre as três execuções, é selecionado o menor MSE. "
            "A redução de cópias de matrizes usa buffers reutilizáveis. A distorção elástica "
            "partilha o núcleo gaussiano entre os dois campos de deslocamento."
        ),
        PageBreak(),
        paragraph("Resultados e discussão", "heading"),
        paragraph(
            f"A execução selecionada usou a semente <b>{best['seed']}</b>. Os pesos foram "
            f"guardados na época <b>{best_epoch}</b>, com MSE de treino "
            f"<b>{decimal(best['train_mse'], 6)}</b> e MSE de validação "
            f"<b>{decimal(best['validation_mse'], 6)}</b>."
        ),
        mse_chart(history, best_epoch),
        paragraph(
            "Figura 1. Evolução do MSE de treino e validação para a execução selecionada. "
            "A época 0 mostra os pesos antes da primeira atualização. A linha tracejada "
            "marca a época dos pesos guardados.",
            "caption",
        ),
        table(run_table, [67, 63, 107, 125, 117]),
        paragraph("Tabela 1. Comparação das três sementes na mesma divisão 80/20.", "caption"),
        table(result_table, [108, 80, 90, 106, 95]),
        paragraph(
            "Tabela 2. Médias das cinco divisões 80/20 com sementes 70 a 74. Nas duas colunas "
            "de perturbações, cada divisão inclui 200 originais e 2 000 variantes. "
            "As intensidades leve e padrão são 0,5 e 1,0, respetivamente.",
            "caption",
        ),
        paragraph(
            "O modelo guardado acertou 200 de 200 originais reservados e 2 175 de 2 200 imagens "
            "no conjunto padrão. Dos 25 erros nesse conjunto, 9 foram 3 classificados como 8 "
            "e 16 foram 8 classificados como 3. O ensaio de esforço a 2× obteve 5 495 acertos "
            "em 6 000 variantes dos mesmos 200 originais, usando três sementes de perturbação."
        ),
        PageBreak(),
        paragraph("Testes, código e conclusões", "heading"),
        paragraph("Testes unitários e de integração", "subhead"),
        paragraph(
            "A execução local com JUnit obteve 109 testes bem-sucedidos. A suite verifica a "
            "leitura e escrita CSV, a codificação de etiquetas, a sigmoide, as métricas, as "
            "perturbações e a seleção dos pesos. O teste de grelha fixa verifica que um "
            "deslocamento altera os descritores e que o modo rejeita a composição com "
            "alinhamento. Os testes de integração exercitam treino, gravação, carregamento "
            "e previsão nos dados fornecidos."
        ),
        paragraph("Código, Javadoc e reprodução", "subhead"),
        paragraph(
            "O pacote inclui o código Java em <font name='Courier'>src/main/java</font>, "
            "os testes em <font name='Courier'>src/test/java</font> e a documentação em "
            "<font name='Courier'>javadoc/index.html</font>. A compilação usa a API Java 21. "
            "O comando <font name='Courier'>make train</font> reproduz a configuração "
            "final. <font name='Courier'>make experiment</font> reproduz a comparação. Os "
            "registos do treino e da validação estão em <font name='Courier'>reports/</font>."
        ),
        paragraph(
            "<font name='Courier'>java -jar perceptron.jar predict --input evalX.csv</font>"
        ),
        paragraph("Conclusões", "subhead"),
        paragraph(
            "Em validação local, medir a forma diretamente na grelha aumentou a exatidão "
            "sob perturbações padrão de 88,72% para 98,59% face à referência de píxeis. "
            "A degradação no ensaio a 2× indica sensibilidade a deformações fortes. "
            "A generalização ao ficheiro oficial será medida no Kaggle."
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
            "O projeto de partida regista o uso do Claude Code (Anthropic) no código, "
            "nos testes, nos ensaios e no relatório. A revisão usou o Codex (OpenAI) "
            "para implementar o modo de grelha fixa, repetir a validação, corrigir os "
            "comandos e preparar esta edição do relatório."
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
