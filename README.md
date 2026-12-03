# Perceptrão 3 ou 8

Problema 4 de Inteligência Artificial 2026/27, Universidade do Algarve. Grupo **PL1-G08**.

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
| `make train` | Treina três sementes numa divisão estratificada 80/20 e guarda o menor MSE de validação. |
| `make experiment` | Repete a comparação em cinco divisões, com sementes 70 a 74. |
| `make verify` | Executa formatação, análise estática, testes, cobertura por classe, Javadoc e build do JAR. |
| `make javadoc` | Gera a referência Java em `build/javadoc/index.html`. |
| `make report` | Gera `report/relatorio.pdf` com Python 3 e ReportLab. |
| `make zip` | Empacota o relatório, o código, os testes, o Javadoc, o modelo e o JAR. |

Para gerar o ficheiro Kaggle com o [modelo treinado](models/model-raw.properties), coloca
`evalX.csv` na pasta do projeto.

```bash
make predict EVAL=evalX.csv
```

O resultado é `submission.csv`, com cabeçalho `id,label`, IDs a começar em 0 e etiquetas
`0` para o dígito 3 e `1` para o 8. Se estiveres a usar o JAR da entrega, podes executar
`java -jar perceptron.jar predict --input evalX.csv` na raiz do pacote extraído.

## Como medimos e treinamos

A divisão é feita nos originais, antes de criar variantes. O treino usa entropia cruzada, mini-lotes,
momentum, regularização L2 e uma média móvel dos pesos. Em cada época são criadas quatro variantes
por original de treino. A paragem antecipada usa o MSE num conjunto de validação fixo.
O [histórico](reports/raw-history.csv) inclui o MSE de treino e validação por época. A
[comparação](reports/experiments/raw.csv) usa os mesmos cinco conjuntos de validação para todos os
perfis e inclui uma experiência com até 180 épocas.

| Perfil, média em cinco divisões | Originais | Perturbações leves | Perturbações padrão |
| --- | ---: | ---: | ---: |
| Sem aumento | 96,20% | 93,82% | 86,47% |
| Aumento padrão | 97,30% | 94,33% | 89,19% |
| Configuração selecionada | 97,10% | 94,82% | 88,88% |
| Configuração selecionada com treino prolongado | 97,20% | 94,93% | 88,98% |

Escolhemos a configuração com perturbações de treino moderadas para privilegiar a robustez a
alterações leves. Na divisão usada para selecionar os pesos guardados, o ensaio prolongado
escolheu exatamente os mesmos pesos da época 43.

Os conjuntos leve e padrão contêm as imagens reservadas mais dez variantes por imagem. Os
resultados são locais e dependem da intensidade do gerador. A exatidão oficial será medida no
Kaggle. `make evaluate` mede os CSV passados ao comando. Com os CSV por defeito, inclui exemplos
usados no treino.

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
