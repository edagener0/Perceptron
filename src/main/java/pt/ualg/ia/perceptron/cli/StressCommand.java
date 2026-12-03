package pt.ualg.ia.perceptron.cli;

import java.io.IOException;
import java.io.PrintStream;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Random;
import java.util.stream.IntStream;
import pt.ualg.ia.perceptron.augmentation.Augmenter;
import pt.ualg.ia.perceptron.augmentation.Perturbation;
import pt.ualg.ia.perceptron.augmentation.RandomAugmenter;
import pt.ualg.ia.perceptron.data.CsvFiles;
import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.evaluation.ConfusionMatrix;
import pt.ualg.ia.perceptron.evaluation.Metrics;
import pt.ualg.ia.perceptron.model.Model;
import pt.ualg.ia.perceptron.model.ModelFile;

/** Evaluates one perturbation at a time on synthetic copies of held-out originals. */
final class StressCommand implements Command {

  private static final String USAGE =
      """
      stress     print CSV with accuracy and errors by perturbation on held-out images
        --model PATH             trained model (default models/model-raw.properties)
        --data PATH              labelled images (default data/dataset.csv)
        --labels PATH            labels (default data/labels.csv)
        --train-fraction X       fraction used during training (default 0.8)
        --split-seed N           training/validation split seed (default 42)
        --copies N               variants per validation image and scenario (default 8)
        --seed N                 seed of audit variants (default 773)
        --combined-intensity X   geometry and noise intensity for the combined scenario (default 1)
      """;

  /** Creates the stateless stress command. */
  StressCommand() {
    // The audit parameters are supplied on each run.
  }

  @Override
  public String name() {
    return "stress";
  }

  @Override
  public String usage() {
    return USAGE;
  }

  @Override
  public void run(Arguments args, PrintStream out) throws IOException {
    Path modelPath = args.path("model", ModelFile.DEFAULT_PATH);
    Path dataPath = args.path("data", "data/dataset.csv");
    Path labelsPath = args.path("labels", "data/labels.csv");
    double trainFraction = args.decimal("train-fraction", 0.8);
    long splitSeed = args.integer("split-seed", 42);
    final long seed = args.integer("seed", 773);
    int copies = args.integer("copies", 8);
    double intensity = args.decimal("combined-intensity", 1);
    args.rejectUnused();
    if (copies < 1) {
      throw new IllegalArgumentException("--copies must be positive");
    }
    final Augmenter combined = new RandomAugmenter(intensity, intensity);

    Model model = ModelFile.load(modelPath);
    Dataset raw = CsvFiles.readDataset(dataPath, labelsPath);
    Dataset heldOut = raw.stratifiedSplit(trainFraction, new Random(splitSeed)).validation();
    if (heldOut.size() == 0) {
      throw new IllegalArgumentException("the split left no validation images");
    }
    out.println("perturbation,images,correct,accuracy,three_as_eight,eight_as_three");
    report(out, "original", model, heldOut);
    for (Perturbation scenario : Perturbation.values()) {
      Augmenter augmenter = scenario == Perturbation.COMBINED ? combined : scenario;
      Dataset expanded = augmenter.expand(heldOut, copies, new Random(seed + scenario.ordinal()));
      int[] variants = IntStream.range(heldOut.size(), expanded.size()).toArray();
      report(out, scenario.id(), model, expanded.select(variants));
    }
  }

  private static void report(PrintStream out, String name, Model model, Dataset examples) {
    ConfusionMatrix matrix = Metrics.confusion(model.perceptron(), examples, model.threshold());
    out.printf(
        Locale.ROOT,
        "%s,%d,%d,%.5f,%d,%d%n",
        name,
        matrix.total(),
        matrix.total() - matrix.errors(),
        matrix.accuracy(),
        matrix.falsePositives(),
        matrix.falseNegatives());
  }
}
