package pt.ualg.ia.perceptron.cli;

import java.io.IOException;
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.TimeUnit;
import java.util.function.BooleanSupplier;
import java.util.function.LongSupplier;
import pt.ualg.ia.perceptron.augmentation.RandomAugmenter;
import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.evaluation.Metrics;
import pt.ualg.ia.perceptron.evaluation.ValidationMetrics;
import pt.ualg.ia.perceptron.model.Model;
import pt.ualg.ia.perceptron.model.ModelFile;
import pt.ualg.ia.perceptron.model.Perceptron;
import pt.ualg.ia.perceptron.training.Trainer;
import pt.ualg.ia.perceptron.training.TrainingConfig;
import pt.ualg.ia.perceptron.training.TrainingData;
import pt.ualg.ia.perceptron.training.TrainingResult;

/** Runs bounded training trials and publishes improvements to a single atomic checkpoint. */
final class SearchCommand implements Command {

  private static final String USAGE =
      """
      search     try several training configurations and keep the lowest validation MSE
        --seconds N              time budget, checked between epochs (default 604800)
        --max-runs N             limit on training trials (default unlimited within budget)
        --seed N                 first trial seed (default 1001)
        --model PATH             resumable model file (default models/model-search.properties)
      """
          + TrainingOptions.USAGE;

  private final LongSupplier nanoTime;

  /**
   * Builds a search command with a monotonic clock.
   *
   * @param nanoTime source of monotonic nanoseconds
   */
  SearchCommand(LongSupplier nanoTime) {
    this.nanoTime = nanoTime;
  }

  @Override
  public String name() {
    return "search";
  }

  @Override
  public String usage() {
    return USAGE;
  }

  @Override
  public void run(Arguments args, PrintStream out) throws IOException {
    Path path = args.path("model", "models/model-search.properties");
    int seconds = args.integer("seconds", 604800);
    int maxRuns = args.integer("max-runs", Integer.MAX_VALUE);
    long seed = args.integer("seed", 1001);
    TrainingOptions options = TrainingOptions.from(args);
    args.rejectUnused();
    if (seconds < 1 || maxRuns < 1) {
      throw new IllegalArgumentException("--seconds and --max-runs must be positive");
    }

    long start = nanoTime.getAsLong();
    long budget = TimeUnit.SECONDS.toNanos(seconds);
    BooleanSupplier permitted = () -> nanoTime.getAsLong() - start < budget;
    Dataset.Split split = options.split(options.loadDataset(), options.splitSeed());
    TrainingData data = options.trainingData(split, options.splitSeed());
    Dataset mild = options.mildValidation(split.validation(), options.splitSeed());
    double bestMse =
        Files.exists(path)
            ? Metrics.mse(ModelFile.load(path).perceptron(), data.validationMonitor())
            : Double.POSITIVE_INFINITY;
    List<Trainer> variants = variants(options);

    int completed = 0;
    while (completed < maxRuns && permitted.getAsBoolean()) {
      int variant = completed % variants.size();
      TrainingResult trial = variants.get(variant).train(data, seed + completed, permitted);
      if (trial.history().epochs() == 0) {
        break;
      }
      completed++;
      Model model = new Model(trial.perceptron(), Perceptron.DEFAULT_THRESHOLD);
      ValidationMetrics metrics =
          ValidationMetrics.measure(model, split.validation(), mild, data.validationMonitor());
      boolean improved = metrics.mse() < bestMse;
      if (improved) {
        ModelFile.save(path, model, metrics);
        bestMse = metrics.mse();
      }
      out.printf(
          Locale.ROOT,
          "trial=%d variant=%d seed=%d epoch=%d original=%.2f%% mild=%.2f%% standard=%.2f%% "
              + "mse=%.8f best_mse=%.8f checkpoint=%s%n",
          completed,
          variant + 1,
          trial.seed(),
          trial.history().bestEpoch(),
          100 * metrics.originalAccuracy(),
          100 * metrics.mildAccuracy(),
          100 * metrics.standardAccuracy(),
          metrics.mse(),
          bestMse,
          improved ? "saved" : "kept");
    }
    out.printf("search stopped after %d trials. Checkpoint path: %s%n", completed, path);
  }

  private static List<Trainer> variants(TrainingOptions options) {
    TrainingConfig config = options.config();
    return List.of(
        options.trainer(),
        new Trainer(
            config.toBuilder().learningRate(config.learningRate() * 0.6).build(),
            options.augmenter()),
        new Trainer(config.toBuilder().l2(config.l2() * 2).build(), RandomAugmenter.standard()));
  }
}
