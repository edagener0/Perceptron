package pt.ualg.ia.perceptron.cli;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import pt.ualg.ia.perceptron.TestData;
import pt.ualg.ia.perceptron.model.ModelFile;

class SearchCommandTest {

  @TempDir Path directory;
  private Path[] data;
  private Path model;
  private final ByteArrayOutputStream output = new ByteArrayOutputStream();
  private final PrintStream log = new PrintStream(output, true, StandardCharsets.UTF_8);

  @BeforeEach
  void writeTrainingFiles() throws IOException {
    data = TestData.writeCsv(directory, TestData.bars(8, 1));
    model = directory.resolve("best.properties");
  }

  @Test
  void savesMetricsNextToTheBestWeightsAndKeepsAnEqualCheckpoint() throws IOException {
    SearchCommand search = new SearchCommand(() -> 0);
    search.run(options("1", "3"), log);
    String saved = Files.readString(model);
    assertTrue(saved.contains("validation.mild_percent="));
    assertEquals(400, ModelFile.load(model).perceptron().inputSize());
    assertTrue(output.toString(StandardCharsets.UTF_8).contains("variant=3"));
    output.reset();
    search.run(options("1", "3"), log);
    assertEquals(saved, Files.readString(model));
    assertTrue(output.toString(StandardCharsets.UTF_8).contains("checkpoint=kept"));
  }

  @Test
  void expiryBeforeTheFirstEpochDoesNotPublishWeights() throws IOException {
    AtomicInteger reads = new AtomicInteger();
    SearchCommand search = new SearchCommand(() -> reads.getAndIncrement() < 2 ? 0 : 1_000_000_000);
    search.run(options("1", "3"), log);
    assertFalse(Files.exists(model));
    assertTrue(output.toString(StandardCharsets.UTF_8).contains("stopped after 0 trials"));
  }

  @Test
  void preparationCanUseTheEntireTimeBudget() throws IOException {
    AtomicInteger reads = new AtomicInteger();
    SearchCommand search =
        new SearchCommand(() -> reads.getAndIncrement() == 0 ? 0 : 1_000_000_000);
    search.run(options("1", "3"), log);
    assertFalse(Files.exists(model));
  }

  @Test
  void rejectsNonpositiveBudgetsAndRunLimits() {
    SearchCommand search = new SearchCommand(() -> 0);
    assertThrows(IllegalArgumentException.class, () -> search.run(options("0", "1"), log));
    assertThrows(IllegalArgumentException.class, () -> search.run(options("1", "0"), log));
  }

  private Arguments options(String seconds, String runs) {
    return new Arguments(
        new String[] {
          "--data",
          data[0].toString(),
          "--labels",
          data[1].toString(),
          "--model",
          model.toString(),
          "--seconds",
          seconds,
          "--max-runs",
          runs,
          "--max-epochs",
          "1",
          "--monitor-copies",
          "0",
          "--copies",
          "0"
        },
        0);
  }
}
