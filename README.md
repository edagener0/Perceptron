# Perceptrão 3 ou 8

[![CI](https://github.com/edagener0/Perceptron/actions/workflows/ci.yml/badge.svg)](https://github.com/edagener0/Perceptron/actions/workflows/ci.yml)

Perceptrão com uma única unidade sigmoide (401 pesos) que distingue os dígitos manuscritos 3 e 8
em imagens de 20×20 píxeis — Problema 4 de Inteligência Artificial 2026/27, grupo **PL1-G08**.

| Número | Nome |
| ------ | ---- |
| a86010 | Martim Neves |
| a88506 | Beatriz Alexandre |
| a61845 | Mariana Afonso |

## Requisitos

- JDK 21 ou superior (`java`, `javac`, `javadoc`, `jar`)
- GNU Make, `curl`, `unzip`, `tar`, `sha256sum`
- Para o relatório: TeX Live com `latexmk`, `pgfplots` e `biblatex`; `drawio` para exportar o diagrama

Não é usada nenhuma ferramenta de build: o `Makefile` compila com `javac` e descarrega as
ferramentas de qualidade para `lib/`, verificando o SHA-256 de cada ficheiro
(ver [config/dependencies.txt](config/dependencies.txt)).

## Utilização

```bash
make help
```

```bash
make train RUNS=32
```

```bash
make predict EVAL=caminho/para/evalX.csv
```

O último comando escreve `submission.csv` (`id,label`, 0 = dígito 3, 1 = dígito 8) a partir do
modelo guardado em [models/model.properties](models/model.properties), sem voltar a treinar.

Outros comandos úteis:

| Comando | Descrição |
| ------- | --------- |
| `make evaluate` | Accuracy e MSE do modelo nas imagens originais e aumentadas |
| `make experiment` | Compara pré-processamentos e funções de perda (resultados em `reports/`) |
| `make figures` | Figuras de dígitos, augmentation, pré-processamento e pesos |
| `make verify` | Formatação, Checkstyle, PMD, SpotBugs, testes, cobertura 100% e Javadoc |
| `make report` | Compila o relatório em `report/relatorio.pdf` |
| `make zip` | Gera `PL1-G08-Problem4.zip` para entrega |

## Abordagem

1. As imagens são limitadas a [0, 1] e filtradas (remoção de píxeis isolados) e normalizadas por *deskew*: os momentos de segunda ordem
   estimam a inclinação do traço, que é removida, e o centro de massa é deslocado para o centro.
2. Em cada época são geradas novas cópias aumentadas (rotação, escala, *shear*, translação,
   distorção elástica, espessura do traço e ruído) de cada imagem de treino.
3. O perceptrão é treinado por descida de gradiente em mini-lotes com *momentum*, regularização
   L2 e entropia cruzada; a paragem antecipada usa o MSE de validação.
4. O treino é repetido com 32 sementes e é guardado o perceptrão com menor MSE de validação.

Os detalhes, experiências e resultados estão no relatório.

## Estrutura

```
src/main/java/pt/ualg/ia/perceptron/
  image/          constantes e operações elementares sobre imagens
  data/           Dataset, leitura/escrita CSV, figuras PNG
  augmentation/   transformações aleatórias para data augmentation
  preprocessing/  deskew, centragem, normalização de escala, filtros
  model/          Perceptron, Model e ficheiro do modelo
  training/       treino SGD, paragem antecipada, múltiplas sementes
  evaluation/     MSE e matriz de confusão
  cli/            interface de linha de comandos
src/test/java/    testes unitários (*Test) e de integração (*IntegrationTest)
```
