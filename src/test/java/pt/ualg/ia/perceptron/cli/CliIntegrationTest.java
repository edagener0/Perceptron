package pt.ualg.ia.perceptron.cli;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import pt.ualg.ia.perceptron.model.ModelFile;

/** End-to-end run of the command-line workflow on the real dataset. */
class CliIntegrationTest {

  @TempDir Path dir;

  @Test
  void trainsOnDatasetAndWritesValidSubmission() throws IOException {
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    PrintStream stream = new PrintStream(out, true, StandardCharsets.UTF_8);
    Cli cli = new Cli(stream, stream);
    Path model = dir.resolve("model.properties");
    assertEquals(
        Cli.OK,
        cli.run(
            "train",
            "--model",
            model.toString(),
            "--history",
            dir.resolve("history.csv").toString(),
            "--runs-report",
            dir.resolve("runs.csv").toString(),
            "--members",
            "2",
            "--max-epochs",
            "15",
            "--copies",
            "1",
            "--monitor-copies",
            "1"));
    assertEquals(400, ModelFile.load(model).perceptron().inputSize());
    Path submission = dir.resolve("submission.csv");
    assertEquals(
        Cli.OK,
        cli.run(
            "predict",
            "--model",
            model.toString(),
            "--input",
            "data/dataset.csv",
            "--output",
            submission.toString()));
    List<String> lines = Files.readAllLines(submission);
    assertEquals("id,label", lines.get(0));
    assertEquals(1001, lines.size());
    int errors = 0;
    List<String> labels = Files.readAllLines(Path.of("data/labels.csv"));
    for (int i = 0; i < 1000; i++) {
      String[] columns = lines.get(i + 1).split(",");
      assertEquals(Integer.toString(i), columns[0]);
      int predicted = Integer.parseInt(columns[1]);
      assertTrue(predicted == 0 || predicted == 1);
      errors += predicted == ("8".equals(labels.get(i).trim()) ? 1 : 0) ? 0 : 1;
    }
    assertTrue(errors < 50, "training-set errors: " + errors);

    Path figures = dir.resolve("figures");
    assertEquals(
        Cli.OK,
        cli.run("preview", "--model", model.toString(), "--output-dir", figures.toString()));
    assertTrue(Files.isRegularFile(figures.resolve("original.png")));
    assertTrue(Files.isRegularFile(figures.resolve("weights.png")));
  }
}
