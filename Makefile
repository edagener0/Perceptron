# Perceptron 3 or 8 - IA Problem 4, group PL1-G05.
# Run `make help` to list the targets.

SHELL := /bin/bash
.SHELLFLAGS := -euo pipefail -c
.DEFAULT_GOAL := help

JAVA_RELEASE := 21
JAVA ?= java
JAVAC ?= javac
JAVADOC ?= javadoc
JAR ?= jar
PYTHON ?= python3
DOCKER ?= docker

LIB := lib
BUILD := build
MAIN_OUT := $(BUILD)/classes
TEST_OUT := $(BUILD)/test-classes
JACOCO_DIR := $(BUILD)/jacoco
JACOCO_EXEC := $(JACOCO_DIR)/jacoco.exec
APP_JAR := $(BUILD)/perceptron.jar

JUNIT_JAR := $(LIB)/junit-platform-console-standalone-6.1.3.jar
JACOCO_AGENT := $(LIB)/org.jacoco.agent-0.8.16-runtime.jar
JACOCO_CLI := $(LIB)/org.jacoco.cli-0.8.16-nodeps.jar
GJF_JAR := $(LIB)/google-java-format-1.37.0-all-deps.jar
CHECKSTYLE_JAR := $(LIB)/checkstyle-14.4.0-all.jar
PMD := $(LIB)/pmd-bin-7.29.0/bin/pmd
SPOTBUGS_LIB := $(LIB)/spotbugs-4.10.5/lib

MAIN_SOURCES := $(shell find src/main/java -name '*.java')
TEST_SOURCES := $(shell find src/test/java -name '*.java')
ALL_SOURCES := $(MAIN_SOURCES) $(TEST_SOURCES)

# google-java-format needs access to javac internals.
GJF_EXPORTS := $(foreach p,api code file parser tree util,--add-exports=jdk.compiler/com.sun.tools.javac.$(p)=ALL-UNNAMED)

MODEL ?= models/model-raw.properties
EVAL ?= evalX.csv
SUBMISSION ?= submission.csv
MEMBERS ?= 64
HOLDOUT_MODEL ?= reports/holdout-model.properties
ARGS ?=
TRAIN_SECONDS ?= 604800
MAX_RUNS ?= 2147483647
TRAIN_SEED ?= $(shell date +%s)
TRAIN_EPOCHS ?= 70
EXPORT ?= build/model-server.properties

GROUP := PL1-G05
ZIP_NAME := $(GROUP)-Problem4.zip

.PHONY: help deps compile compile-tests format format-check checkstyle pmd spotbugs lint \
        test unit-test integration-test coverage javadoc jar verify ci \
        train train-holdout search predict evaluate stress experiment cross-validate preview figures diagram report zip clean distclean \
        docker-train docker-stop docker-status docker-export docker-smoke

help: ## List the available targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

DEPS_STAMP := $(LIB)/.stamp

deps: $(DEPS_STAMP) ## Download and verify the build tools into lib/

$(DEPS_STAMP): config/dependencies.txt scripts/fetch-deps.sh
	bash scripts/fetch-deps.sh
	@touch $@

compile: $(MAIN_OUT)/.stamp ## Compile the application

$(MAIN_OUT)/.stamp: $(MAIN_SOURCES)
	@rm -rf $(MAIN_OUT) && mkdir -p $(MAIN_OUT)
	$(JAVAC) --release $(JAVA_RELEASE) -Xlint:all -Werror -encoding UTF-8 -d $(MAIN_OUT) $(MAIN_SOURCES)
	@touch $@

compile-tests: $(TEST_OUT)/.stamp ## Compile the unit and integration tests

$(TEST_OUT)/.stamp: $(MAIN_OUT)/.stamp $(TEST_SOURCES) $(DEPS_STAMP)
	@rm -rf $(TEST_OUT) && mkdir -p $(TEST_OUT)
	$(JAVAC) --release $(JAVA_RELEASE) -Xlint:all -Werror -encoding UTF-8 \
	  -cp $(MAIN_OUT):$(JUNIT_JAR) -d $(TEST_OUT) $(TEST_SOURCES)
	@touch $@

format: $(DEPS_STAMP) ## Format every Java file with google-java-format
	$(JAVA) $(GJF_EXPORTS) -jar $(GJF_JAR) --replace $(ALL_SOURCES)

format-check: $(DEPS_STAMP) ## Fail if a Java file is not formatted
	$(JAVA) $(GJF_EXPORTS) -jar $(GJF_JAR) --dry-run --set-exit-if-changed $(ALL_SOURCES)

checkstyle: $(DEPS_STAMP) ## Lint with Checkstyle (Google style)
	$(JAVA) -jar $(CHECKSTYLE_JAR) -c config/checkstyle/google_checks.xml $(ALL_SOURCES)

pmd: $(DEPS_STAMP) ## Static analysis with PMD
	$(PMD) check --no-progress --no-cache -R config/pmd/ruleset.xml -d src/main/java -f text

spotbugs: compile $(DEPS_STAMP) ## Bytecode analysis with SpotBugs
	$(JAVA) -jar $(SPOTBUGS_LIB)/spotbugs.jar -textui -effort:max -low \
	  -exclude config/spotbugs/exclude.xml -exitcode $(MAIN_OUT)

lint: format-check checkstyle pmd spotbugs ## Run every formatter and linter check

unit-test: compile-tests $(DEPS_STAMP) ## Run the unit tests with coverage
	@mkdir -p $(JACOCO_DIR) && rm -f $(JACOCO_EXEC)
	$(JAVA) -javaagent:$(JACOCO_AGENT)=destfile=$(JACOCO_EXEC),append=true \
	  -jar $(JUNIT_JAR) execute --class-path $(MAIN_OUT):$(TEST_OUT) --scan-class-path \
	  --include-classname '.*Test' --exclude-classname '.*IntegrationTest' --fail-if-no-tests --disable-banner --details=summary

integration-test: compile-tests $(DEPS_STAMP) ## Run the integration tests with coverage
	@mkdir -p $(JACOCO_DIR)
	$(JAVA) -javaagent:$(JACOCO_AGENT)=destfile=$(JACOCO_EXEC),append=true \
	  -jar $(JUNIT_JAR) execute --class-path $(MAIN_OUT):$(TEST_OUT) --scan-class-path \
	  --include-classname '.*IntegrationTest' --fail-if-no-tests --disable-banner --details=summary

test: unit-test integration-test ## Run all tests

coverage: test $(DEPS_STAMP) ## Coverage report and 100% check for every class
	$(JAVA) -jar $(JACOCO_CLI) report $(JACOCO_EXEC) --classfiles $(MAIN_OUT) \
	  --sourcefiles src/main/java --html $(JACOCO_DIR)/html --xml $(JACOCO_DIR)/jacoco.xml \
	  --csv $(JACOCO_DIR)/jacoco.csv --name "Perceptron 3 or 8"
	bash scripts/check-coverage.sh $(JACOCO_DIR)/jacoco.csv

javadoc: ## Generate the Javadoc (fails on any warning)
	@rm -rf $(BUILD)/javadoc
	$(JAVADOC) --release $(JAVA_RELEASE) -Xdoclint:all -Werror -quiet -package -encoding UTF-8 \
	  -docencoding UTF-8 -charset UTF-8 -windowtitle "Perceptron 3 or 8" \
	  -d $(BUILD)/javadoc -sourcepath src/main/java -subpackages pt.ualg.ia.perceptron

jar: compile ## Build the executable jar
	$(JAR) --create --file $(APP_JAR) --main-class pt.ualg.ia.perceptron.cli.Main -C $(MAIN_OUT) .

verify: lint coverage javadoc jar ## Everything the CI checks

ci: deps verify ## Download the tools and run every check

train: compile ## Average MEMBERS perceptrons trained on all images and save to models/
	$(JAVA) -cp $(MAIN_OUT) pt.ualg.ia.perceptron.cli.Main train --members $(MEMBERS) --model $(MODEL) $(ARGS)

train-holdout: compile ## Same training with 20% of the originals withheld, to measure it honestly
	$(JAVA) -cp $(MAIN_OUT) pt.ualg.ia.perceptron.cli.Main train --members $(MEMBERS) --holdout 0.2 \
	  --model $(HOLDOUT_MODEL) --history reports/holdout-history.csv \
	  --runs-report reports/holdout-runs.csv $(ARGS)

search: jar ## Run a bounded local hyperparameter search with an atomic checkpoint
	$(JAVA) -jar $(APP_JAR) search --seconds $(TRAIN_SECONDS) --max-runs $(MAX_RUNS) \
	  --seed $(TRAIN_SEED) --model "$(EXPORT)" $(ARGS)

predict: compile ## Write the Kaggle submission: make predict EVAL=path/evalX.csv
	$(JAVA) -cp $(MAIN_OUT) pt.ualg.ia.perceptron.cli.Main predict --model "$(MODEL)" \
	  --input "$(EVAL)" --output "$(SUBMISSION)"

evaluate: compile ## Accuracy of the saved model on the labelled data
	$(JAVA) -cp $(MAIN_OUT) pt.ualg.ia.perceptron.cli.Main evaluate --model $(MODEL) $(ARGS)

stress: compile ## Compare isolated perturbations on the held-out split
	@$(JAVA) -cp $(MAIN_OUT) pt.ualg.ia.perceptron.cli.Main stress --model "$(MODEL)" $(ARGS)

experiment: compile ## Reproduce the experiments of the report (results in reports/experiments)
	JAVA="$(JAVA)" bash scripts/run-experiments.sh

cross-validate: compile ## Measure accuracy on disjoint test folds with internal early stopping
	@$(JAVA) -cp $(MAIN_OUT) pt.ualg.ia.perceptron.cli.Main cross-validate $(ARGS)

figures: compile ## Preview the images and their augmented variants
	$(JAVA) -cp $(MAIN_OUT) pt.ualg.ia.perceptron.cli.Main preview --model $(MODEL)

preview: figures

docker-train: ## Start the server trainer in the background (seven-day budget by default)
	TRAIN_SECONDS=$(TRAIN_SECONDS) MAX_RUNS=$(MAX_RUNS) TRAIN_SEED=$(TRAIN_SEED) \
	  TRAIN_EPOCHS=$(TRAIN_EPOCHS) \
	  $(DOCKER) compose up --build --detach trainer

docker-stop: ## Stop the trainer while preserving its checkpoint volume
	$(DOCKER) compose stop trainer

docker-status: ## Show the trainer state, recent trials and validation scores
	$(DOCKER) compose ps --all trainer
	$(DOCKER) compose logs --tail=15 trainer
	@mkdir -p "$(BUILD)"
	@file="$$(mktemp "$(BUILD)/checkpoint.XXXXXX")"; trap 'rm -f -- "$$file"' EXIT; \
	  if $(DOCKER) compose cp trainer:/results/model.properties "$$file" 2>/dev/null; then \
	    grep '^validation\.' "$$file"; \
	  fi

docker-export: ## Download the best weights and accompanying scores to EXPORT
	mkdir -p "$$(dirname "$(EXPORT)")"
	@file="$$(mktemp "$(EXPORT).XXXXXX")"; trap 'rm -f -- "$$file"' EXIT; \
	  $(DOCKER) compose cp trainer:/results/model.properties "$$file"; \
	  grep -q '^input-format=raw-pixels-v1$$' "$$file"; \
	  grep '^validation\.' "$$file"; \
	  mv -- "$$file" "$(EXPORT)"

docker-smoke: ## Verify that the container can train and export a checkpoint
	@mkdir -p "$(BUILD)"
	@file="$$(mktemp "$(BUILD)/checkpoint.XXXXXX")"; project="perceptron-smoke-$$$$"; \
	  compose() { $(DOCKER) compose --project-name "$$project" "$$@"; }; \
	  trap 'rm -f -- "$$file"; compose down --volumes' EXIT; \
	  TRAIN_SECONDS=90 MAX_RUNS=1 TRAIN_EPOCHS=1 compose up --build \
	    --abort-on-container-exit --exit-code-from trainer trainer; \
	  COMPOSE_PROJECT_NAME="$$project" $(MAKE) docker-status; \
	  COMPOSE_PROJECT_NAME="$$project" $(MAKE) docker-export EXPORT="$$file"

diagram: ## Export the draw.io class diagram to PDF
	drawio --export --format pdf --crop --output docs/class-diagram.pdf docs/class-diagram.drawio

report: ## Build the report PDF (LaTeX; tables are generated from the CSV results)
	$(PYTHON) report/build_tables.py
	cd report && if command -v latexmk >/dev/null 2>&1; then \
	  latexmk -pdf -interaction=nonstopmode -halt-on-error relatorio.tex; \
	else \
	  pdflatex -interaction=nonstopmode -halt-on-error relatorio.tex >/dev/null && \
	  bibtex relatorio >/dev/null && \
	  pdflatex -interaction=nonstopmode -halt-on-error relatorio.tex >/dev/null && \
	  pdflatex -interaction=nonstopmode -halt-on-error relatorio.tex; \
	fi

zip: report javadoc jar ## Build the submission zip (report, code, tests, javadoc, model)
	PYTHON="$(PYTHON)" bash scripts/package-submission.sh "$(ZIP_NAME)" "$(APP_JAR)" "$(BUILD)/javadoc"

clean: ## Remove build outputs
	rm -rf $(BUILD) $(ZIP_NAME)

distclean: clean ## Remove build outputs and downloaded tools
	rm -rf $(LIB)
