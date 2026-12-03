package pt.ualg.ia.perceptron.model;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import pt.ualg.ia.perceptron.evaluation.ValidationMetrics;

class ModelFileTest {

  @TempDir Path dir;

  @Test
  void savesAndLoadsModel() throws IOException {
    double[] weights = new double[401];
    weights[0] = 0.125;
    weights[1] = -3.5e-7;
    weights[400] = 42;
    Model model = new Model(new Perceptron(weights), 0.4);
    Path file = dir.resolve("models/m.properties");
    ModelFile.save(file, model);
    assertEquals(model, ModelFile.load(file));
  }

  @Test
  void rejectsMissingProperties() throws IOException {
    Path file =
        Files.writeString(
            dir.resolve("m.properties"), "input-format=raw-pixels-v1\nthreshold=0.5\n");
    assertThrows(IllegalArgumentException.class, () -> ModelFile.load(file));
  }

  @Test
  void rejectsMalformedNumbers() throws IOException {
    Path file =
        Files.writeString(
            dir.resolve("m.properties"),
            "input-format=raw-pixels-v1\nthreshold=0.5\nweights=1,x\n");
    assertThrows(IllegalArgumentException.class, () -> ModelFile.load(file));
  }

  @Test
  void rejectsNonRawModelFormats() throws IOException {
    Path file = Files.writeString(dir.resolve("old.properties"), "input-format=descriptors\n");
    assertThrows(IllegalArgumentException.class, () -> ModelFile.load(file));
  }

  @Test
  void atomicallyReplacesWeightsAndTheirValidationMetrics() throws IOException {
    Path path = dir.resolve("checkpoint.properties");
    ModelFile.save(path, new Model(new Perceptron(new double[401]), 0.5));
    double[] weights = new double[401];
    weights[1] = 2;
    Model replacement = new Model(new Perceptron(weights), 0.5);
    ModelFile.save(path, replacement, new ValidationMetrics(0.125, 0.75, 0.625, 0.5));
    assertEquals(replacement, ModelFile.load(path));
    assertTrue(Files.readString(path).contains("validation.mild_percent=62.5000"));
    try (var files = Files.list(dir)) {
      assertEquals(1, files.count());
    }
  }

  @Test
  void rejectsTheFilesystemRootAsModelOutput() {
    Model model = new Model(new Perceptron(new double[401]), 0.5);
    assertThrows(IllegalArgumentException.class, () -> ModelFile.save(dir.getRoot(), model));
  }
}
