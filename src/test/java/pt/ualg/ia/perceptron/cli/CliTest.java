package pt.ualg.ia.perceptron.cli;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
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
import pt.ualg.ia.perceptron.augmentation.Perturbation;
import pt.ualg.ia.perceptron.model.Model;
import pt.ualg.ia.perceptron.model.ModelFile;
import pt.ualg.ia.perceptron.model.Perceptron;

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
        "--members",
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
    assertTrue(out().contains("2 members"));
    assertTrue(out().contains("no holdout"));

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
    assertTrue(Files.isRegularFile(figures.resolve("perturbations.png")));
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
    assertTrue(err().contains("--augment-profile must be mixed, fixed or shift-focused"));
  }

  @Test
  void trainsWithTheShiftFocusedProfile() throws IOException {
    Path checkpoint = dir.resolve("shift.properties");
    assertEquals(
        Cli.OK,
        run(
            "train",
            "--data",
            data.toString(),
            "--labels",
            labels.toString(),
            "--model",
            checkpoint.toString(),
            "--history",
            dir.resolve("shift-history.csv").toString(),
            "--runs-report",
            dir.resolve("shift-runs.csv").toString(),
            "--members",
            "1",
            "--max-epochs",
            "2",
            "--augment-profile",
            "shift-focused"));
    assertTrue(Files.isRegularFile(checkpoint));
  }

  @Test
  void stressReportsOnlyHeldOutImagesAndTheirSeparateVariants() throws IOException {
    Path model = dir.resolve("constant.properties");
    ModelFile.save(model, new Model(new Perceptron(new double[401]), 0.5));
    assertEquals(
        Cli.OK,
        run(
            "stress",
            "--model",
            model.toString(),
            "--data",
            data.toString(),
            "--labels",
            labels.toString(),
            "--copies",
            "2"));
    List<String> rows = out().lines().toList();
    assertEquals(Perturbation.values().length + 2, rows.size());
    assertEquals("original,6,3,0.50000,0,3", rows.get(1));
    for (int i = 0; i < Perturbation.values().length; i++) {
      assertEquals(Perturbation.values()[i].id() + ",12,6,0.50000,0,6", rows.get(i + 2));
    }
  }

  @Test
  void stressRejectsMissingVariantsOrAnEmptyValidationSplit() throws IOException {
    assertEquals(Cli.USAGE_ERROR, run("stress", "--copies", "0"));
    assertEquals(Cli.USAGE_ERROR, run("stress", "--combined-intensity", "-1"));
    Path model = dir.resolve("constant.properties");
    ModelFile.save(model, new Model(new Perceptron(new double[401]), 0.5));
    assertEquals(
        Cli.USAGE_ERROR,
        run(
            "stress",
            "--model",
            model.toString(),
            "--data",
            data.toString(),
            "--labels",
            labels.toString(),
            "--train-fraction",
            "0.999"));
    assertTrue(err().contains("the split left no validation images"));
  }

  @Test
  void changingCombinedIntensityLeavesTheIsolatedScenariosTheSame() throws IOException {
    Path checkpoint = dir.resolve("bars.properties");
    double[] weights = new double[401];
    for (int i = 0; i < 400; i++) {
      weights[i + 1] = i % 20 < 10 ? -1 : 1;
    }
    ModelFile.save(checkpoint, new Model(new Perceptron(weights), 0.5));

    List<String> mild = stress(checkpoint, "0.5");
    List<String> severe = stress(checkpoint, "6");
    int last = mild.size() - 1;
    assertEquals(mild.subList(0, last), severe.subList(0, last));
    assertTrue(mild.getLast().startsWith("combined,"));
    assertTrue(severe.getLast().startsWith("combined,"));
    assertNotEquals(mild.getLast(), severe.getLast());
  }

  private List<String> stress(Path checkpoint, String intensity) {
    out.reset();
    assertEquals(
        Cli.OK,
        run(
            "stress",
            "--model",
            checkpoint.toString(),
            "--data",
            data.toString(),
            "--labels",
            labels.toString(),
            "--combined-intensity",
            intensity));
    return out().lines().toList();
  }

  @Test
  void crossValidationTestsEachOriginalAndAllRequestedCopies() {
    assertEquals(Cli.OK, crossValidate("0.8", "--runs", "2"));
    List<String> rows = out().lines().toList();
    assertEquals(5, rows.size());
    String[] total = rows.getLast().split(",");
    assertEquals("total", total[0]);
    assertEquals("30", total[2]);
    assertEquals("90", total[5]);
    assertEquals("90", total[8]);
  }

  @Test
  void crossValidationRejectsEmptyInnerSets() {
    assertEquals(Cli.USAGE_ERROR, crossValidate("0.001"));
    assertEquals(Cli.USAGE_ERROR, crossValidate("0.999"));
    assertTrue(err().contains("the inner split needs training and validation images"));
  }

  @Test
  void crossValidationRejectsAnInvalidRunCount() {
    assertEquals(Cli.USAGE_ERROR, crossValidate("0.8", "--runs", "0"));
    assertTrue(err().contains("--runs and --members must be positive"));
    assertEquals(Cli.USAGE_ERROR, crossValidate("0.8", "--members", "0"));
    assertEquals(Cli.USAGE_ERROR, crossValidate("0.8", "--runs", "2", "--members", "2"));
    assertTrue(err().contains("choose either --runs or --members"));
  }

  @Test
  void crossValidationAveragesMembers() {
    assertEquals(Cli.OK, crossValidate("0.8", "--members", "2"));
    String[] total = out().lines().toList().getLast().split(",");
    assertEquals("total", total[0]);
    assertEquals("30", total[2]);
  }

  @Test
  void trainsWithHoldoutAndMeasuresIt() throws IOException {
    Path model = dir.resolve("holdout.properties");
    assertEquals(
        Cli.OK,
        run(
            "train",
            "--data",
            data.toString(),
            "--labels",
            labels.toString(),
            "--model",
            model.toString(),
            "--history",
            dir.resolve("h.csv").toString(),
            "--runs-report",
            dir.resolve("r.csv").toString(),
            "--members",
            "2",
            "--holdout",
            "0.2",
            "--max-epochs",
            "2",
            "--copies",
            "0",
            "--monitor-copies",
            "1"));
    assertTrue(out().contains("holdout of 6 originals"));
    assertTrue(Files.readString(model).contains("validation.original_percent="));
  }

  @Test
  void trainRejectsInvalidHoldouts() {
    assertEquals(Cli.USAGE_ERROR, run("train", "--holdout", "1"));
    assertEquals(Cli.USAGE_ERROR, run("train", "--holdout", "-0.1"));
    assertTrue(err().contains("--holdout must be in [0, 1)"));
  }

  private int crossValidate(String fraction, String... extra) {
    var arguments =
        new ArrayList<>(
            List.of(
                "cross-validate",
                "--data",
                data.toString(),
                "--labels",
                labels.toString(),
                "--folds",
                "3",
                "--train-fraction",
                fraction,
                "--monitor-copies",
                "2",
                "--max-epochs",
                "1"));
    arguments.addAll(List.of(extra));
    return run(arguments.toArray(String[]::new));
  }
}
