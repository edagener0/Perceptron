package pt.ualg.ia.perceptron.training;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class TrainingHistoryTest {

  @TempDir Path dir;

  private final TrainingHistory history =
      new TrainingHistory(new double[] {0.25, 0.1, 0.05}, new double[] {0.3, 0.12, 0.2}, 1);

  @Test
  void exposesTheBestEpoch() {
    assertEquals(2, history.epochs());
    assertEquals(0.12, history.bestValidationMse());
    assertEquals(0.1, history.bestTrainingMse());
    assertArrayEquals(new double[] {0.25, 0.1, 0.05}, history.trainingMse());
    assertArrayEquals(new double[] {0.3, 0.12, 0.2}, history.validationMse());
  }

  @Test
  void copiesTheSeries() {
    double[] train = {1, 2};
    TrainingHistory h = new TrainingHistory(train, new double[] {1, 2}, 0);
    train[0] = 9;
    h.trainingMse()[1] = 9;
    h.validationMse()[1] = 9;
    assertArrayEquals(new double[] {1, 2}, h.trainingMse());
    assertArrayEquals(new double[] {1, 2}, h.validationMse());
  }

  @Test
  void rejectsInconsistentSeries() {
    assertThrows(
        IllegalArgumentException.class, () -> new TrainingHistory(new double[0], new double[0], 0));
    assertThrows(
        IllegalArgumentException.class, () -> new TrainingHistory(new double[1], new double[2], 0));
    assertThrows(
        IllegalArgumentException.class,
        () -> new TrainingHistory(new double[1], new double[1], -1));
    assertThrows(
        IllegalArgumentException.class, () -> new TrainingHistory(new double[1], new double[1], 1));
  }

  @Test
  void writesCsv() throws IOException {
    Path out = dir.resolve("r/history.csv");
    history.writeCsv(out);
    assertEquals(
        "epoch,train_mse,validation_mse\n"
            + "0,0.25000000,0.30000000\n"
            + "1,0.10000000,0.12000000\n"
            + "2,0.05000000,0.20000000\n",
        Files.readString(out).replace(System.lineSeparator(), "\n"));
  }
}
