package pt.ualg.ia.perceptron.cli;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import pt.ualg.ia.perceptron.TestData;

class CliTest {

  @TempDir Path dir;

  private final ByteArrayOutputStream out = new ByteArrayOutputStream();
  private final ByteArrayOutputStream err = new ByteArrayOutputStream();
  private Cli cli;
  private Path data;
  private Path labels;

  @BeforeEach
  void setUp() throws IOException {
    cli =
        new Cli(
            new PrintStream(out, true, StandardCharsets.UTF_8),
            new PrintStream(err, true, StandardCharsets.UTF_8));
    Path[] files = TestData.writeCsv(dir, TestData.bars(15, 3));
    data = files[0];
    labels = files[1];
  }

  private String out() {
    return out.toString(StandardCharsets.UTF_8);
  }

  private String err() {
    return err.toString(StandardCharsets.UTF_8);
  }

  private int run(String... args) {
    List<String> all = new ArrayList<>(Arrays.asList(args));
    return cli.run(all.toArray(new String[0]));
  }

  private int train(Path model) {
    return run(
        "train",
        "--data",
        data.toString(),
        "--labels",
        labels.toString(),
        "--model",
        model.toString(),
        "--history",
        dir.resolve("history.csv").toString(),
        "--runs-report",
        dir.resolve("runs.csv").toString(),
        "--runs",
        "2",
        "--max-epochs",
        "3",
        "--augment-profile",
        "fixed",
        "--copies",
        "0",
        "--monitor-copies",
        "0");
  }

  @Test
  void printsUsageForHelpAndWithoutArguments() {
    assertEquals(Cli.OK, run("help"));
    assertEquals(Cli.OK, run("--help"));
    assertEquals(Cli.USAGE_ERROR, run());
    assertTrue(out().contains("usage: perceptron"));
    assertTrue(out().contains("predict"));
  }

  @Test
  void rejectsUnknownCommands() {
    assertEquals(Cli.USAGE_ERROR, run("fly"));
    assertTrue(err().contains("unknown command 'fly'"));
  }

  @Test
  void reportsInvalidOptionsWithTheCommandUsage() {
    assertEquals(Cli.USAGE_ERROR, run("predict", "--modle", "x"));
    assertTrue(err().contains("unknown option --modle"));
    assertTrue(err().contains("--model PATH"));
  }

  @Test
  void reportsMissingFiles() {
    assertEquals(Cli.IO_ERROR, run("predict", "--model", dir.resolve("none").toString()));
    assertTrue(err().contains("NoSuchFileException"));
  }

  @Test
  void trainsPredictsAndEvaluates() throws IOException {
    Path model = dir.resolve("models/model.properties");
    assertEquals(Cli.OK, train(model));
    assertTrue(Files.isRegularFile(model));
    assertEquals(5, Files.readAllLines(dir.resolve("history.csv")).size());
    assertEquals(3, Files.readAllLines(dir.resolve("runs.csv")).size());
    assertTrue(out().contains("best of 2 runs"));

    Path submission = dir.resolve("submission.csv");
    assertEquals(
        Cli.OK,
        run(
            "predict",
            "--model",
            model.toString(),
            "--input",
            data.toString(),
            "--output",
            submission.toString()));
    List<String> lines = Files.readAllLines(submission);
    assertEquals("id,label", lines.get(0));
    assertEquals(31, lines.size());
    assertTrue(out().contains("30 images classified"));

    assertEquals(
        Cli.OK,
        run(
            "evaluate",
            "--model",
            model.toString(),
            "--data",
            data.toString(),
            "--labels",
            labels.toString(),
            "--copies",
            "1",
            "--seed",
            "3"));
    assertTrue(out().contains("original  images=30"));
    assertTrue(out().contains("augmented images=30"));
  }

  @Test
  void runsExperiments() throws IOException {
    Path csv = dir.resolve("exp/experiments.csv");
    assertEquals(
        Cli.OK,
        run(
            "experiment",
            "--data",
            data.toString(),
            "--labels",
            labels.toString(),
            "--losses",
            "cross-entropy;mse",
            "--splits",
            "2",
            "--max-epochs",
            "2",
            "--copies",
            "0",
            "--monitor-copies",
            "0",
            "--output",
            csv.toString()));
    List<String> rows = Files.readAllLines(csv);
    assertEquals(3, rows.size());
    assertTrue(rows.get(1).startsWith("cross-entropy,"));
    assertTrue(rows.get(2).startsWith("mse,"));
  }

  @Test
  void rejectsExperimentsWithoutSplits() {
    assertEquals(
        Cli.USAGE_ERROR,
        run("experiment", "--splits", "0", "--output", dir.resolve("e.csv").toString()));
  }

  @Test
  void writesPreviewFiguresWithAndWithoutModel() {
    Path figures = dir.resolve("figures");
    String[] preview = {
      "preview",
      "--data",
      data.toString(),
      "--labels",
      labels.toString(),
      "--output-dir",
      figures.toString(),
      "--model",
      dir.resolve("model.properties").toString(),
      "--seed",
      "1"
    };
    assertEquals(Cli.OK, run(preview));
    assertTrue(Files.isRegularFile(figures.resolve("original.png")));
    assertTrue(Files.isRegularFile(figures.resolve("augmented.png")));
    assertFalse(Files.exists(figures.resolve("weights.png")));
    assertEquals(Cli.OK, train(dir.resolve("model.properties")));
    assertEquals(Cli.OK, run(preview));
    assertTrue(Files.isRegularFile(figures.resolve("weights.png")));
  }

  @Test
  void refusesFormerImageProcessingOptions() {
    assertEquals(Cli.USAGE_ERROR, run("train", "--pipeline", "deskew"));
    assertTrue(err().contains("unknown option --pipeline"));
  }

  @Test
  void rejectsUnknownAugmentationProfiles() {
    assertEquals(Cli.USAGE_ERROR, run("train", "--augment-profile", "unknown"));
    assertTrue(err().contains("--augment-profile must be mixed or fixed"));
  }
}
