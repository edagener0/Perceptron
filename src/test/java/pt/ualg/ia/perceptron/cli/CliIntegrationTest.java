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
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/** End-to-end run of the command-line workflow on the real dataset. */
class CliIntegrationTest {

  @TempDir Path dir;

  @ParameterizedTest
  @ValueSource(strings = {"despeckle,deskew", "shape-grid"})
  void trainsOnDatasetAndWritesValidSubmission(String pipeline) throws IOException {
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
            "--runs",
            "2",
            "--pipeline",
            pipeline,
            "--max-epochs",
            "15",
            "--copies",
            "1",
            "--monitor-copies",
            "1"));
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
      int predicted = Integer.parseInt(lines.get(i + 1).split(",")[1]);
      errors += predicted == ("8".equals(labels.get(i).trim()) ? 1 : 0) ? 0 : 1;
    }
    assertTrue(errors < 50, "training-set errors: " + errors);

    Path figures = dir.resolve("figures");
    assertEquals(
        Cli.OK,
        cli.run(
            "preview",
            "--model",
            model.toString(),
            "--pipeline",
            pipeline,
            "--output-dir",
            figures.toString()));
    assertTrue(Files.isRegularFile(figures.resolve("preprocessed.png")));
    assertEquals(!"shape-grid".equals(pipeline), Files.exists(figures.resolve("weights.png")));
  }
}
