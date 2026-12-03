package pt.ualg.ia.perceptron.cli;

import java.io.BufferedWriter;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;
import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.data.OutputFiles;
import pt.ualg.ia.perceptron.evaluation.Metrics;
import pt.ualg.ia.perceptron.model.Model;
import pt.ualg.ia.perceptron.model.ModelFile;
import pt.ualg.ia.perceptron.model.Perceptron;
import pt.ualg.ia.perceptron.training.MultiStartTrainer;
import pt.ualg.ia.perceptron.training.TrainingData;
import pt.ualg.ia.perceptron.training.TrainingResult;

/** Trains several perceptrons with different seeds and saves the one with lowest validation MSE. */
final class TrainCommand implements Command {

  private static final String USAGE =
      """
      train      train perceptrons with several seeds and keep the lowest validation MSE
        --model PATH             output model (default models/model-shape.properties)
        --history PATH           MSE per epoch of the best run (default reports/shape-history.csv)
        --runs-report PATH       summary of every run (default reports/shape-runs.csv)
        --runs N                 number of seeds (default 3)
        --seed N                 first seed (default 1)
      """
          + TrainingOptions.USAGE;

  /** Creates the command. */
  TrainCommand() {
    // Stateless: options are parsed on each run.
  }

  @Override
  public String name() {
    return "train";
  }

  @Override
  public String usage() {
    return USAGE;
  }

  @Override
  public void run(Arguments args, PrintStream out) throws IOException {
    Path modelPath = args.path("model", ModelFile.DEFAULT_PATH);
    Path historyPath = args.path("history", "reports/shape-history.csv");
    final Path runsPath = args.path("runs-report", "reports/shape-runs.csv");
    int runs = args.integer("runs", 3);
    long seed = args.integer("seed", 1);
    TrainingOptions options = TrainingOptions.from(args);
    args.rejectUnused();

    Dataset.Split split = options.split(options.loadDataset(), options.splitSeed());
    TrainingData data = options.trainingData(split, options.splitSeed());
    List<TrainingResult> results =
        new MultiStartTrainer(options.trainer()).trainAll(data, seed, runs);
    TrainingResult best = results.get(0);
    Model model = new Model(options.pipeline(), best.perceptron(), Perceptron.DEFAULT_THRESHOLD);
    ModelFile.save(modelPath, model);
    best.history().writeCsv(historyPath);
    writeRuns(runsPath, results, data);

    Dataset cleanValidation = options.pipeline().apply(split.validation());
    out.printf(
        Locale.ROOT,
        "training: %d images, validation: %d images, pipeline: %s, loss: %s%n",
        split.training().size(),
        split.validation().size(),
        options.pipeline(),
        options.config().loss().id());
    out.printf(
        Locale.ROOT,
        "best of %d runs: seed %d, epoch %d of %d%n",
        runs,
        best.seed(),
        best.history().bestEpoch(),
        best.history().epochs());
    out.printf(
        Locale.ROOT,
        "MSE: training %.5f, validation %.5f%n",
        best.history().bestTrainingMse(),
        best.validationMse());
    out.printf(
        Locale.ROOT,
        "validation accuracy: original %.4f, augmented %.4f%n",
        Metrics.confusion(best.perceptron(), cleanValidation, model.threshold()).accuracy(),
        Metrics.confusion(best.perceptron(), data.validationMonitor(), model.threshold())
            .accuracy());
    out.println("model saved to " + modelPath);
  }

  private static void writeRuns(Path path, List<TrainingResult> results, TrainingData data)
      throws IOException {
    OutputFiles.prepare(path);
    try (BufferedWriter w = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
      w.write("seed,best_epoch,epochs,train_mse,validation_mse,validation_accuracy\n");
      for (TrainingResult r : results) {
        w.write(
            String.format(
                Locale.ROOT,
                "%d,%d,%d,%.6f,%.6f,%.4f%n",
                r.seed(),
                r.history().bestEpoch(),
                r.history().epochs(),
                r.history().bestTrainingMse(),
                r.validationMse(),
                Metrics.confusion(r.perceptron(), data.validationMonitor(), 0.5).accuracy()));
      }
    }
  }
}
