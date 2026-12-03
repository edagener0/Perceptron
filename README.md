# Perceptrão 3 ou 8

[![CI](https://github.com/edagener0/Perceptron/actions/workflows/ci.yml/badge.svg)](https://github.com/edagener0/Perceptron/actions/workflows/ci.yml)

Perceptrão com uma única unidade sigmoide e 219 pesos para distinguir os dígitos manuscritos 3 e 8
em imagens de 20×20 píxeis. Problema 4 de Inteligência Artificial 2026/27, grupo **PL1-G08**.

| Número | Nome |
| ------ | ---- |
| a86010 | Martim Neves |
| a88506 | Beatriz Alexandre |
| a61845 | Mariana Afonso |

## Requisitos

- JDK 21 ou superior (`java`, `javac`, `javadoc`, `jar`)
- GNU Make, `curl`, `unzip`, `tar`, `sha256sum`
- Python 3 e ReportLab para gerar o PDF. O pacote ZIP usa a biblioteca padrão do Python.

O `Makefile` compila com `javac` e descarrega as ferramentas de qualidade para `lib/`,
verificando o SHA-256 de cada ficheiro. [Lista de dependências](config/dependencies.txt)

## Utilização

```bash
make help
```

```bash
make train
```

```bash
make predict EVAL=caminho/para/evalX.csv
```

O último comando escreve `submission.csv` com `id,label`, em que 0 representa o dígito 3 e 1
representa o dígito 8. Usa o [modelo já treinado](models/model-shape.properties).

A partir da raiz do ZIP de entrega extraído, também podes executar o JAR incluído.

```powershell
java -jar perceptron.jar predict --input evalX.csv --output submission.csv
```

| Comando | Descrição |
| ------- | --------- |
| `make evaluate` | Accuracy e MSE do modelo nas imagens originais e aumentadas |
| `make experiment` | Compara o modelo de píxeis com a versão de grelha fixa (resultados em `reports/`) |
| `make figures` | Figuras de originais e variantes perturbadas |
| `make verify` | Formatação, Checkstyle, PMD, SpotBugs, testes, cobertura 100% e Javadoc |
| `make report` | Compila o relatório em `report/relatorio.pdf` |
| `make zip` | Gera `PL1-G08-Problem4.zip` para entrega |

## Modelo sem reposicionamento

O pipeline `shape-grid` aplica um desfoque ligeiro e mede os contornos, as cavidades e a
distribuição dos gradientes na grelha original. As faixas e células dos histogramas ocupam as
mesmas coordenadas para todas as imagens. O perceptrão recebe 218 descritores e usa 219 pesos,
incluindo o viés. O treino gera novas perturbações a cada época e seleciona os pesos pelo menor
MSE de validação.

| Validação local | Píxeis sem alinhamento | Descritores de forma |
| --- | ---: | ---: |
| Imagens originais | 97,10% | 99,60% |
| Perturbações leves | 94,53% | 99,23% |
| Perturbações padrão | 88,72% | 98,59% |

O [ensaio](reports/experiments/shape.csv) usa cinco divisões 80/20 estratificadas. As cópias
perturbadas de validação vêm só dos 200 originais reservados em cada divisão. Os resultados
medem a validação local com o gerador de perturbações do projeto.

`make train` repete o treino com três sementes e escreve o histórico em
[reports/shape-history.csv](reports/shape-history.csv). `make experiment` repete as divisões
com sementes 70 a 74. `make report` gera o relatório atualizado a partir dos CSVs em `reports/`.

## Estrutura

```
src/main/java/pt/ualg/ia/perceptron/
  image/          constantes e operações elementares sobre imagens
  data/           Dataset, leitura/escrita CSV, figuras PNG
  augmentation/   transformações aleatórias para data augmentation
  preprocessing/  extração de descritores em grelha fixa e filtros
  model/          Perceptron, Model e ficheiro do modelo
  training/       treino SGD, paragem antecipada, múltiplas sementes
  evaluation/     MSE e matriz de confusão
  cli/            interface de linha de comandos
src/test/java/    testes unitários (*Test) e de integração (*IntegrationTest)
```
