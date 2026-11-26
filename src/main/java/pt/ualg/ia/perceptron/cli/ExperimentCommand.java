package pt.ualg.ia.perceptron.cli;

import java.io.BufferedWriter;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Random;
import java.util.stream.LongStream;
import pt.ualg.ia.perceptron.augmentation.RandomAugmenter;
import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.data.OutputFiles;
import pt.ualg.ia.perceptron.evaluation.Metrics;
import pt.ualg.ia.perceptron.preprocessing.Pipeline;
import pt.ualg.ia.perceptron.training.LossFunction;
import pt.ualg.ia.perceptron.training.Trainer;
import pt.ualg.ia.perceptron.training.TrainingData;
import pt.ualg.ia.perceptron.training.TrainingResult;

/**
 * Compares preprocessing pipelines and loss functions by repeated stratified hold-out: each
 * combination is trained on several random splits and the validation metrics are averaged.
 *
 * <p>Besides the validation set perturbed with the reference intensity, accuracy is also measured
 * on a mildly perturbed copy (intensity {@value #MILD_INTENSITY}), closer to the "small" noise and
 * transformations announced for the evaluation set.
 */
final class ExperimentCommand implements Command {

  /** Intensity of the mild perturbations of the additional validation set. */
  static final double MILD_INTENSITY = 0.5;

  private static final String USAGE =
      """
      experiment compare pipelines and losses over several random splits
        --pipelines LIST         pipelines separated by ';' (default none;center;deskew)
        --losses LIST            losses separated by ';' (default mse;cross-entropy)
        --splits N               random splits per combination (default 4)
        --output PATH            results table (default reports/experiments.csv)
      """
          + TrainingOptions.USAGE;

  /** Creates the command. */
  ExperimentCommand() {
    // Stateless: options are parsed on each run.
  }

  @Override
  public String name() {
    return "experiment";
  }

  @Override
  public String usage() {
    return USAGE;
  }

  @Override
  public void run(Arguments args, PrintStream out) throws IOException {
    final String[] pipelines = args.string("pipelines", "none;center;deskew").split(";");
    final String[] losses = args.string("losses", "mse;cross-entropy").split(";");
    int splits = args.integer("splits", 4);
    Path output = args.path("output", "reports/experiments.csv");
    TrainingOptions base = TrainingOptions.from(args);
    args.rejectUnused();
    if (splits < 1) {
      throw new IllegalArgumentException("--splits must be >= 1");
    }

    Dataset all = base.loadDataset();
    OutputFiles.prepare(output);
    try (BufferedWriter w = Files.newBufferedWriter(output, StandardCharsets.UTF_8)) {
      String header =
          "pipeline,loss,validation_mse,augmented_accuracy,original_accuracy,mild_accuracy,best_epoch";
      w.write(header + "\n");
      out.println(header);
      for (String pipelineSpec : pipelines) {
        for (String lossId : losses) {
          String row = evaluate(all, base, Pipeline.parse(pipelineSpec), lossId, splits);
          w.write(row + "\n");
          out.println(row);
        }
      }
    }
  }

  private static String evaluate(
      Dataset all, TrainingOptions base, Pipeline pipeline, String lossId, int splits) {
    LossFunction loss = LossFunction.fromId(lossId);
    TrainingOptions options =
        new TrainingOptions(
            base.data(),
            base.labels(),
            base.config().toBuilder().loss(loss).build(),
            base.augmenter(),
            pipeline,
            base.trainFraction(),
            base.splitSeed(),
            base.monitorCopies());
    Trainer trainer = options.trainer();
    double[][] metrics =
        LongStream.range(base.splitSeed(), base.splitSeed() + splits)
            .parallel()
            .mapToObj(s -> trainOnSplit(all, options, trainer, s))
            .toArray(double[][]::new);
    double[] mean = new double[metrics[0].length];
    for (double[] m : metrics) {
      for (int k = 0; k < m.length; k++) {
        mean[k] += m[k] / splits;
      }
    }
    return String.format(
        Locale.ROOT,
        "%s,%s,%.5f,%.4f,%.4f,%.4f,%.1f",
        pipeline.toString().replace(',', '+'),
        loss.id(),
        mean[0],
        mean[1],
        mean[2],
        mean[3],
        mean[4]);
  }

  private static double[] trainOnSplit(
      Dataset all, TrainingOptions options, Trainer trainer, long seed) {
    Dataset.Split split = options.split(all, seed);
    TrainingData data = options.trainingData(split, seed);
    TrainingResult r = trainer.train(data, seed);
    Dataset original = options.pipeline().apply(split.validation());
    Dataset mild =
        options
            .pipeline()
            .apply(
                new RandomAugmenter(MILD_INTENSITY, MILD_INTENSITY)
                    .expand(split.validation(), options.monitorCopies(), new Random(seed)));
    return new double[] {
      r.validationMse(),
      Metrics.confusion(r.perceptron(), data.validationMonitor(), 0.5).accuracy(),
      Metrics.confusion(r.perceptron(), original, 0.5).accuracy(),
      Metrics.confusion(r.perceptron(), mild, 0.5).accuracy(),
      r.history().bestEpoch()
    };
  }
}
