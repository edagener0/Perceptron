# Perceptrão 3 ou 8

Problema 4 de Inteligência Artificial 2026/27, Universidade do Algarve. Grupo **PL1-G05**.

| Número | Nome |
| --- | --- |
| a86010 | Martim Neves |
| a88506 | Beatriz Alexandre |
| a61845 | Mariana Afonso |

O modelo é um perceptrão sigmoide com os **400 píxeis brutos e 401 pesos**, incluindo o viés.
Cada valor entra tal como está no CSV, na posição original. A leitura valida que cada imagem tem
400 valores finitos. A previsão usa apenas a soma ponderada, a sigmoide e o limiar de 0,5.

## Treinar, testar e prever

Usa Java 21 ou superior e GNU Make. O fluxo de verificação também usa Bash, curl, unzip, tar e
sha256sum. O projeto descarrega as versões fixadas e verifica a soma SHA-256 de cada dependência.

| Comando | Resultado |
| --- | --- |
| `make train` | Treina 64 perceptrões, cada um com a sua divisão 90/10 das 1 000 imagens, e guarda a média dos pesos. |
| `make train-holdout` | A mesma receita com 20% dos originais reservados, para medir o modelo em imagens nunca vistas. |
| `make experiment` | Repete a comparação em cinco divisões, com sementes 70 a 74. |
| `make cross-validate` | Testa cada imagem original uma vez, com conjuntos internos para treino e paragem antecipada. |
| `make stress` | Mede o modelo guardado por perturbação e conta os erros de 3 para 8 e de 8 para 3. |
| `make verify` | Executa formatação, análise estática, testes, cobertura por classe, Javadoc e build do JAR. |
| `make javadoc` | Gera a referência Java em `build/javadoc/index.html`. |
| `make report` | Gera `report/relatorio.pdf` com LaTeX (pdflatex, BibTeX e pgfplots; usa latexmk se existir); as tabelas vêm dos CSV em `reports/`. |
| `make zip` | Empacota o relatório, o código, os testes, o Javadoc, o modelo e o JAR. |

Para gerar o ficheiro Kaggle com o [modelo treinado](models/model-raw.properties), coloca
`evalX.csv` na pasta do projeto.

```bash
make predict EVAL=evalX.csv
```

O resultado é `submission.csv`, com cabeçalho `id,label`, IDs a começar em 0 e etiquetas
`0` para o dígito 3 e `1` para o 8. Se estiveres a usar o JAR da entrega, podes executar
`java -jar perceptron.jar predict --input evalX.csv` na raiz do pacote extraído.

## Resultado no Kaggle

A competição decorreu a 9 de dezembro de 2026. **Resultado final: 87,7%, 8.º lugar** (equipa
IA2627P1G5). Na parte pública estávamos em 4.º. As duas submissões selecionadas usam os 400
píxeis brutos, sem pré-processamento. Os ficheiros estão em [reports/kaggle/](reports/kaggle/).

| Submissão | Modelo | Public score |
| --- | --- | ---: |
| Modelo entregue | [model-raw.properties](models/model-raw.properties) | 86,1% |
| Retreino A, geometria 1,4, 8 membros | [model-retrainA.properties](reports/kaggle/model-retrainA.properties) | 86,3% |

As estimativas locais no cenário de referência (87,9% a 88,2%) ficaram a menos de 0,5 pontos
do resultado final. O cenário leve (94,7% a 94,8%) sobrestimou-o em 7 pontos. No `evalX.csv`, o centro
de massa dos dígitos varia 0,90 px, tanto como no nosso cenário de referência (0,83 px) e muito mais
do que nos originais de treino (0,20 px), e os deslocamentos são a perturbação que mais erros causa
na auditoria. Com 200 originais reservados, a receita A teve a mesma exatidão nos
deslocamentos e ficou ligeiramente abaixo em oito de dez cenários, por isso a diferença de 0,2 pontos
no Kaggle é ruído.

```bash
python3 scripts/kaggle_analysis.py stats dataset=data/dataset.csv evalX=data/evalX.csv
python3 scripts/kaggle_analysis.py perturb data/dataset.csv build/stress-set.csv
make predict MODEL=reports/kaggle/model-retrainA.properties EVAL=data/evalX.csv
```

## Como medimos e treinamos

O [modelo entregue](models/model-raw.properties) é a média dos pesos de 64 perceptrões. Cada um
treina com 90% das 1 000 imagens e usa os outros 10% para a paragem antecipada, numa divisão
diferente. Como a saída só depende dos pesos através de `z = w · x`, a média é outra vez um único
perceptrão com 401 pesos. Reduz a variância entre execuções e aproveita todas as imagens. O
[modelo de avaliação](reports/holdout-model.properties) usa a mesma receita com 20% dos originais
reservados e guarda a exatidão nesses originais.

| Receita, quatro atribuições de cinco grupos | Originais | Perturbações leves | Perturbações padrão |
| --- | ---: | ---: | ---: |
| Um perceptrão por grupo | 96,90% | 94,55% | 87,75% |
| Média de 16 perceptrões por grupo | 97,18% | 94,69% | 87,88% |

Os [resultados por atribuição](reports/experiments/averaging.csv) mostram a média à frente nos
originais e nas perturbações leves nas quatro atribuições e nas padrão em três. Os varrimentos de
cópias por época, épocas, L2, taxa de aprendizagem, média móvel, intensidade e dureza da perda
ficaram todos dentro de ±0,2 pontos percentuais: o perceptrão sobre píxeis brutos está perto do
limite da sua fronteira linear.

A divisão é feita nos originais, antes de criar variantes. O treino usa uma aproximação suave do
erro de classificação (`smooth-accuracy`), mini-lotes, momentum, regularização L2, uma média móvel
dos pesos e um aquecimento linear da taxa de aprendizagem nas primeiras 250 atualizações. Em cada época são criadas quatro variantes
por original de treino. A paragem antecipada usa o MSE num conjunto de validação fixo.
O [histórico](reports/raw-history.csv) inclui o MSE de treino e validação por época do membro com menor MSE de validação. A
[comparação](reports/experiments/raw.csv) usa os mesmos cinco conjuntos de validação para todos os
perfis e inclui uma experiência com até 180 épocas. Cada variante de treino tem uma
probabilidade de 25% de usar intensidade leve, 40% de usar a intensidade configurada e 35%
de usar intensidade padrão. O parâmetro `--augment-profile fixed` reproduz o perfil anterior.

| Perfil, média em cinco divisões | Originais | Perturbações leves | Perturbações padrão |
| --- | ---: | ---: | ---: |
| Sem aumento | 96,20% | 93,82% | 86,47% |
| Aumento padrão | 97,30% | 94,33% | 89,19% |
| Perfil fixo anterior | 97,10% | 94,82% | 88,88% |
| Perfil fixo prolongado | 97,20% | 94,93% | 88,98% |
| Mistura de intensidades | 97,40% | 94,84% | 88,98% |
| Reforço de deslocamento | 97,20% | 94,44% | 88,76% |
| Mistura com perda MSE | 97,70% | 94,81% | 89,14% |

O modelo guardado usa a mistura de intensidades com a perda `smooth-accuracy` e taxa de
aprendizagem 0,03. Esta perda vale `g(-k·s·z)`, com `s = 2t - 1` e `k = 4`: aproxima-se de 1 quando a
decisão está errada e de 0 quando está certa. O gradiente dá mais peso aos exemplos perto da
fronteira de decisão. A perda quadrática (`--loss mse`, taxa 0,055) continua disponível.
Testámos também um classificador RBF sobre os mesmos píxeis como diagnóstico. Atingiu 98,48%
sob perturbações leves e 97,35% sob perturbações padrão. O modelo entregue conserva a unidade
sigmoide única pedida no enunciado.

Os conjuntos leve e padrão contêm as imagens reservadas mais dez variantes por imagem. Os
resultados são locais e dependem da intensidade do gerador. No Kaggle, o cenário padrão foi o que
mais se aproximou do resultado. `make evaluate` mede os CSV passados ao comando. Com os CSV por defeito, inclui exemplos
usados no treino.

### Comparação com grupos de teste disjuntos

Cada original integra o teste de um único grupo. O treino e a paragem antecipada usam os restantes
originais numa divisão interna 90/10. As cópias sintéticas dos originais de teste só entram no
cálculo da exatidão. Os [resultados por grupo](reports/experiments/cross-validation.csv)
incluem 1 000 originais e 11 000 exemplos em cada intensidade, contando os originais.

| Grupos | Perda | Originais | Perturbações leves | Perturbações padrão |
| ---: | --- | ---: | ---: | ---: |
| 5 | Entropia cruzada | 96,70% | 94,25% | 87,37% |
| 5 | Quadrática | 97,00% | 94,47% | 87,76% |
| 10 | Entropia cruzada | 96,90% | 94,66% | 87,87% |
| 10 | Quadrática | 97,20% | 94,65% | 87,92% |
| 5 | `smooth-accuracy` | 97,00% | 94,66% | 87,97% |
| 10 | `smooth-accuracy` | 97,10% | 94,68% | 88,05% |

A [comparação entre perdas](reports/experiments/loss-comparison.csv) repete o ensaio de cinco
grupos com quatro atribuições de grupos (sementes 201 a 204). A perda `smooth-accuracy` ficou à
frente da quadrática nas quatro, nas perturbações leves e nas padrão.

| Perda, média de quatro atribuições | Originais | Perturbações leves | Perturbações padrão |
| --- | ---: | ---: | ---: |
| Quadrática | 96,95% | 94,47% | 87,70% |
| `smooth-accuracy` | 96,95% | 94,63% | 87,88% |

```bash
make cross-validate ARGS='--split-seed 201 --train-fraction 0.9'
```

Com `--runs 3`, a validação repete o treino com três sementes em cada grupo e escolhe os pesos
pelo MSE da validação interna, tal como o treino de entrega. Isto permite testar o efeito de
repetir o treino sobre as mesmas imagens de teste. Os [resultados das repetições por grupo](reports/experiments/cross-validation-runs.csv)
usam a perda quadrática, a semente de divisão 202 e uma fração interna de treino de 0,9.

| Sementes por grupo | Originais | Perturbações leves | Perturbações padrão |
| ---: | ---: | ---: | ---: |
| 1 | 97,20% | 94,65% | 87,92% |
| 3 | 97,20% | 94,66% | 87,86% |
| 7 | 97,10% | 94,75% | 87,83% |

```bash
make cross-validate ARGS='--loss mse --split-seed 202 --folds 10 --train-fraction 0.9 --runs 3'
```

No ensaio com perda quadrática, testámos também escolher o limiar na validação interna, entre
0,30 e 0,70. O limiar fixo de
0,50 acertou 9 671 de 11 000 exemplos à intensidade padrão no ensaio de dez grupos. A escolha
do limiar pela exatidão sob perturbações leves acertou 9 644 nesse mesmo teste. A configuração
de entrega usa o limiar 0,50.

### Robustez por perturbação

O modelo entregue usou todas as imagens no treino, por isso a auditoria usa o modelo de
avaliação. `make stress MODEL=reports/holdout-model.properties ARGS='--copies 12'` compara-o nos 200
originais reservados e em 2 400 cópias por cenário. Reproduz a divisão reservada, por defeito com
semente 42 e fração 0,8. O [CSV da auditoria](reports/experiments/perturbations.csv) inclui ambas
as direções de erro.

| Cenário | Exatidão | 3 → 8 | 8 → 3 |
| --- | ---: | ---: | ---: |
| Originais | 98,00% | 4 | 0 |
| Rotação | 96,29% | 58 | 31 |
| Deslocamento nos dois eixos | 90,50% | 130 | 98 |
| Ruído isolado | 97,71% | 41 | 14 |
| Perturbações combinadas | 87,58% | 170 | 128 |

Para simular perturbações mais fortes, usa
`make stress MODEL=reports/holdout-model.properties ARGS='--copies 10 --seed 642 --combined-intensity 1.5'`. Nos três ensaios com
sementes 642 a 644, o modelo de avaliação teve 77,50% com intensidade combinada 1,5 e 66,85% com
intensidade 2,0. Cada valor agrega 6 000 cópias sintéticas dos 200 originais reservados.

O perfil `shift-focused` usa 60% de cópias deslocadas até 1,5 px por eixo e 40% da mistura.
Nos [ensaios emparelhados](reports/experiments/paired-stress.csv) com entropia cruzada, subiu de 91,51% para 91,76%
nos deslocamentos em dois eixos e desceu de 94,84% para 94,44% no cenário leve.
Os desenhos sintéticos adicionais e a seleção de variantes difíceis também produziram ganhos
localizados. A previsão continua a usar os 400 valores de entrada tal como estão no CSV.

```bash
make train MODEL=build/model-shift.properties ARGS='--loss cross-entropy --augment-profile shift-focused --history build/shift-history.csv --runs-report build/shift-runs.csv'
make stress MODEL=build/model-shift.properties ARGS='--copies 12'
```

## Pesquisa de até sete dias no servidor

Com Docker Engine e Docker Compose v2, estes comandos arrancam o treino, mostram o estado e
copiam o melhor modelo para a máquina onde o comando é executado.

```bash
make docker-train
make docker-status
make docker-export EXPORT=build/model-server.properties
```

O orçamento por defeito é `TRAIN_SECONDS=604800`. Podes limitar um ensaio inicial com
`make docker-train TRAIN_SECONDS=3600 MAX_RUNS=12`. `TRAIN_EPOCHS` limita cada tentativa e
`TRAIN_SEED` torna a sequência de configurações e sementes reproduzível. O tempo é medido
entre épocas. `make docker-stop` para o processo e preserva o volume.

O serviço alterna três configurações e regista a percentagem original, leve e padrão após
cada tentativa. Só substitui o checkpoint quando o MSE de validação melhora. O ficheiro inclui
os pesos e as respetivas propriedades `validation.*`, publicadas numa única operação atómica.
O volume de Docker permite que uma nova execução compare as tentativas com o modelo já guardado.
Guarda o volume se quiseres retomar. Mantém a configuração de validação para comparar os valores.

Se tens acesso ao servidor por um contexto Docker remoto, corre os mesmos alvos com
`DOCKER='docker --context perceptron-servidor'`. Com o contexto remoto, o alvo
`docker-export` escreve o ficheiro localmente. Usa o ficheiro exportado para prever assim.

```bash
make predict MODEL=build/model-server.properties EVAL=evalX.csv
```

A pesquisa também funciona localmente com `make search TRAIN_SECONDS=1800 MAX_RUNS=12`.
O tempo adicional permite experimentar outras configurações. Aumentar as épocas do mesmo
perceptrão mantém a fronteira linear e a paragem antecipada termina uma tentativa estagnada.

## Organização

- `data/` e `evaluation/` tratam da leitura, divisão e medição dos dados.
- `augmentation/` gera exemplos sintéticos durante o treino e a validação de robustez.
- `training/` implementa o treino e a seleção da melhor época.
- `model/` contém o perceptrão e a persistência atómica de pesos e métricas.
- `src/test/java/` cobre as operações e o fluxo treino, gravação e previsão.
