package pt.ualg.ia.perceptron.model;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import pt.ualg.ia.perceptron.preprocessing.Pipeline;

class ModelFileTest {

  @TempDir Path dir;

  @Test
  void savesAndLoadsModel() throws IOException {
    Model model =
        new Model(
            Pipeline.parse("median,deskew"),
            new Perceptron(new double[] {0.125, -3.5e-7, 42}),
            0.4);
    Path file = dir.resolve("models/m.properties");
    ModelFile.save(file, model);
    assertEquals(model, ModelFile.load(file));
  }

  @Test
  void rejectsMissingProperties() throws IOException {
    Path file = Files.writeString(dir.resolve("m.properties"), "pipeline=none\nthreshold=0.5\n");
    assertThrows(IllegalArgumentException.class, () -> ModelFile.load(file));
  }

  @Test
  void rejectsMalformedNumbers() throws IOException {
    Path file =
        Files.writeString(
            dir.resolve("m.properties"), "pipeline=none\nthreshold=0.5\nweights=1,x\n");
    assertThrows(IllegalArgumentException.class, () -> ModelFile.load(file));
  }
}
