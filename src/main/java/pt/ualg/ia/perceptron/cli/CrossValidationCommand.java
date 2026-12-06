package pt.ualg.ia.perceptron.cli;

import java.io.IOException;
import java.io.PrintStream;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.stream.IntStream;
import pt.ualg.ia.perceptron.augmentation.RandomAugmenter;
import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.data.StratifiedFolds;
import pt.ualg.ia.perceptron.evaluation.ConfusionMatrix;
import pt.ualg.ia.perceptron.evaluation.Metrics;
import pt.ualg.ia.perceptron.model.Perceptron;
import pt.ualg.ia.perceptron.training.AveragingTrainer;
import pt.ualg.ia.perceptron.training.MultiStartTrainer;
import pt.ualg.ia.perceptron.training.TrainingData;

/** Tests every original once, with separate images for training, early stopping and scoring. */
final class CrossValidationCommand implements Command {

  /** Distance between the internal split seeds of the averaged members of a fold. */
  private static final long MEMBER_SEED_STRIDE = 7919;

  private static final String USAGE =
      """
      cross-validate  print accuracy over disjoint test folds with internal early stopping
        --folds N                number of test folds (default 5)
        --runs N                 training seeds per fold, keeping the lowest validation MSE
                                 (default 1)
        --members N              perceptrons averaged per fold, each with its own internal split
                                 (default 1); cannot be combined with --runs
        --train-fraction and --split-seed apply to the internal split and fold assignment.
      """
          + TrainingOptions.USAGE;

  /** Creates the stateless cross-validation command. */
  CrossValidationCommand() {
    // The configuration is read from the command line.
  }

  @Override
  public String name() {
    return "cross-validate";
  }

  @Override
  public String usage() {
    return USAGE;
  }

  @Override
  public void run(Arguments args, PrintStream out) throws IOException {
    final int count = args.integer("folds", 5);
    int runs = args.integer("runs", 1);
    int members = args.integer("members", 1);
    final TrainingOptions options = TrainingOptions.from(args);
    args.rejectUnused();
    if (runs < 1 || members < 1) {
      throw new IllegalArgumentException("--runs and --members must be positive");
    }
    if (runs > 1 && members > 1) {
      throw new IllegalArgumentException("choose either --runs or --members");
    }
    StratifiedFolds folds =
        new StratifiedFolds(options.loadDataset(), count, new Random(options.splitSeed()));
    List<Score> scores =
        IntStream.range(0, count)
            .parallel()
            .mapToObj(i -> evaluate(options, folds.split(i), i, runs, members))
            .toList();
    out.println(
        "fold,original_correct,original_count,original_accuracy,"
            + "mild_correct,mild_count,mild_accuracy,standard_correct,standard_count,standard_accuracy");
    for (int i = 0; i < scores.size(); i++) {
      out.printf(Locale.ROOT, "%d,%s%n", i + 1, scores.get(i).csv());
    }
    out.println("total," + scores.stream().reduce(Score::plus).orElseThrow().csv());
  }

  private static Score evaluate(
      TrainingOptions options, Dataset.Split outer, int fold, int runs, int members) {
    long seed = options.splitSeed() + fold;
    Perceptron model =
        members == 1
            ? new MultiStartTrainer(options.trainer())
                .trainAll(innerData(options, outer, seed), seed, runs)
                .getFirst()
                .perceptron()
            : new AveragingTrainer(options.trainer())
                .train(
                    member -> innerData(options, outer, seed + MEMBER_SEED_STRIDE * member),
                    seed,
                    members)
                .perceptron();
    Dataset test = outer.validation();
    Dataset mild = options.mildValidation(test, seed);
    Dataset standard =
        RandomAugmenter.standard().expand(test, options.monitorCopies(), new Random(seed));
    return new Score(count(model, test), count(model, mild), count(model, standard));
  }

  /** Splits the training part of a fold into the images used for training and early stopping. */
  private static TrainingData innerData(TrainingOptions options, Dataset.Split outer, long seed) {
    Dataset.Split inner = options.split(outer.training(), seed);
    if (inner.training().size() == 0 || inner.validation().size() == 0) {
      throw new IllegalArgumentException("the inner split needs training and validation images");
    }
    return options.trainingData(inner, seed);
  }

  private static Count count(Perceptron model, Dataset examples) {
    ConfusionMatrix matrix = Metrics.confusion(model, examples, Perceptron.DEFAULT_THRESHOLD);
    return new Count(matrix.total() - matrix.errors(), matrix.total());
  }

  private record Score(Count original, Count mild, Count standard) {
    Score plus(Score other) {
      return new Score(
          original.plus(other.original), mild.plus(other.mild), standard.plus(other.standard));
    }

    String csv() {
      return original.csv() + "," + mild.csv() + "," + standard.csv();
    }
  }

  private record Count(int correct, int total) {
    Count plus(Count other) {
      return new Count(correct + other.correct, total + other.total);
    }

    String csv() {
      return String.format(Locale.ROOT, "%d,%d,%.5f", correct, total, (double) correct / total);
    }
  }
}
