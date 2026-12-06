package pt.ualg.ia.perceptron.cli;

import java.io.BufferedWriter;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.data.OutputFiles;
import pt.ualg.ia.perceptron.evaluation.Metrics;
import pt.ualg.ia.perceptron.evaluation.ValidationMetrics;
import pt.ualg.ia.perceptron.model.Model;
import pt.ualg.ia.perceptron.model.ModelFile;
import pt.ualg.ia.perceptron.model.Perceptron;
import pt.ualg.ia.perceptron.training.AveragingTrainer;
import pt.ualg.ia.perceptron.training.LossFunction;
import pt.ualg.ia.perceptron.training.TrainingData;
import pt.ualg.ia.perceptron.training.TrainingResult;

/**
 * Trains several perceptrons on different training/validation splits and saves the perceptron whose
 * weights are their mean.
 *
 * <p>With {@code --holdout 0} (the default) every image is used: each member holds out its own part
 * of the data for early stopping. With a positive holdout, that fraction of the originals is set
 * aside before training, never seen by any member, and used to measure the saved weights.
 */
final class TrainCommand implements Command {

  /** Fraction of each class used by a member for training; the rest drives its early stopping. */
  static final double MEMBER_TRAIN_FRACTION = 0.9;

  private static final String USAGE =
      """
      train      train perceptrons on different splits and save the mean of their weights
        --model PATH             output model (default models/model-raw.properties)
        --history PATH           MSE per epoch of the member with the lowest validation MSE
                                 (default reports/raw-history.csv)
        --runs-report PATH       summary of every member (default reports/raw-runs.csv)
        --members N              number of averaged perceptrons (default 32)
        --seed N                 seed of the first member (default 1)
        --holdout X              fraction of the originals withheld from every member and used to
                                 measure the saved weights, in [0, 1) (default 0)
        --train-fraction X       fraction of a member's images used for training (default 0.9)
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
    final Path modelPath = args.path("model", ModelFile.DEFAULT_PATH);
    final Path historyPath = args.path("history", "reports/raw-history.csv");
    final Path runsPath = args.path("runs-report", "reports/raw-runs.csv");
    final int members = args.integer("members", 32);
    final long seed = args.integer("seed", 1);
    double holdout = args.decimal("holdout", 0);
    TrainingOptions options =
        TrainingOptions.from(args, LossFunction.SMOOTH_ACCURACY, MEMBER_TRAIN_FRACTION);
    args.rejectUnused();
    if (!(holdout >= 0 && holdout < 1)) {
      throw new IllegalArgumentException("--holdout must be in [0, 1)");
    }

    Dataset all = options.loadDataset();
    Dataset pool = all;
    Dataset heldOut = null;
    if (holdout > 0) {
      Dataset.Split outer = all.stratifiedSplit(1 - holdout, new Random(options.splitSeed()));
      pool = outer.training();
      heldOut = outer.validation();
    }
    final Dataset images = pool;
    AveragingTrainer.AveragedResult result =
        new AveragingTrainer(options.trainer())
            .train(
                memberSeed -> {
                  long splitSeed = options.splitSeed() + memberSeed;
                  return options.trainingData(options.split(images, splitSeed), splitSeed);
                },
                seed,
                members);
    Model model = new Model(result.perceptron(), Perceptron.DEFAULT_THRESHOLD);
    ValidationMetrics validation =
        heldOut == null
            ? null
            : ValidationMetrics.measure(
                model,
                heldOut,
                options.mildValidation(heldOut, options.splitSeed()),
                options.standardValidation(heldOut, options.splitSeed()));
    ModelFile.save(modelPath, model, validation);
    TrainingResult best =
        result.members().stream()
            .min(Comparator.comparingDouble(TrainingResult::validationMse))
            .orElseThrow();
    best.history().writeCsv(historyPath);
    writeMembers(runsPath, result.members(), options, images);

    out.printf(
        Locale.ROOT,
        "%d members, %d images each split %.0f/%.0f, loss: %s%n",
        members,
        images.size(),
        100 * options.trainFraction(),
        100 * (1 - options.trainFraction()),
        options.config().loss().id());
    out.printf(
        Locale.ROOT,
        "best member: seed %d, epoch %d of %d, MSE training %.5f, validation %.5f%n",
        best.seed(),
        best.history().bestEpoch(),
        best.history().epochs(),
        best.history().bestTrainingMse(),
        best.validationMse());
    if (validation == null) {
      out.println("no holdout: every image was used to train the saved weights");
    } else {
      out.printf(
          Locale.ROOT,
          "holdout of %d originals: accuracy original %.4f, mild %.4f, standard %.4f, MSE %.5f%n",
          heldOut.size(),
          validation.originalAccuracy(),
          validation.mildAccuracy(),
          validation.standardAccuracy(),
          validation.mse());
    }
    out.println("model saved to " + modelPath);
  }

  /** Writes one row per member, measured on that member's own validation monitor. */
  private static void writeMembers(
      Path path, List<TrainingResult> results, TrainingOptions options, Dataset images)
      throws IOException {
    OutputFiles.prepare(path);
    try (BufferedWriter w = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
      w.write("seed,best_epoch,epochs,train_mse,validation_mse,validation_accuracy\n");
      for (TrainingResult r : results) {
        long splitSeed = options.splitSeed() + r.seed();
        TrainingData data = options.trainingData(options.split(images, splitSeed), splitSeed);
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
