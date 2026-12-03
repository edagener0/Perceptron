FROM eclipse-temurin:21-jdk-noble AS build
WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends make \
    && rm -rf /var/lib/apt/lists/*
COPY Makefile ./
COPY src ./src
RUN make jar

FROM eclipse-temurin:21-jre-noble
WORKDIR /app
RUN install -d -o 10001 -g 10001 /results
COPY --from=build /app/build/perceptron.jar ./perceptron.jar
COPY data/dataset.csv data/labels.csv ./data/
USER 10001:10001
ENTRYPOINT ["java", "-jar", "/app/perceptron.jar"]
