package pt.ualg.ia.perceptron.cli;

import java.io.IOException;
import java.io.PrintStream;
import java.util.Locale;
import java.util.Random;
import pt.ualg.ia.perceptron.augmentation.RandomAugmenter;
import pt.ualg.ia.perceptron.data.CsvFiles;
import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.evaluation.ConfusionMatrix;
import pt.ualg.ia.perceptron.evaluation.Metrics;
import pt.ualg.ia.perceptron.model.Model;
import pt.ualg.ia.perceptron.model.ModelFile;

/** Measures the accuracy and MSE of a saved model on a labelled dataset. */
final class EvaluateCommand implements Command {

  private static final String USAGE =
      """
      evaluate   measure a saved model on labelled images, original and augmented
        --model PATH             trained model (default models/model-shape.properties)
        --data PATH              images (default data/dataset.csv)
        --labels PATH            labels (default data/labels.csv)
        --copies N               augmented copies per image (default 10)
        --seed N                 augmentation seed (default 2026)
      """;

  /** Creates the command. */
  EvaluateCommand() {
    // Stateless: options are parsed on each run.
  }

  @Override
  public String name() {
    return "evaluate";
  }

  @Override
  public String usage() {
    return USAGE;
  }

  @Override
  public void run(Arguments args, PrintStream out) throws IOException {
    Model model = ModelFile.load(args.path("model", ModelFile.DEFAULT_PATH));
    Dataset raw =
        CsvFiles.readDataset(
            args.path("data", "data/dataset.csv"), args.path("labels", "data/labels.csv"));
    int copies = args.integer("copies", 10);
    long seed = args.integer("seed", 2026);
    args.rejectUnused();

    Dataset augmented =
        RandomAugmenter.standard().expand(raw, copies, new Random(seed)).select(tail(raw, copies));
    report(out, "original", model, raw);
    report(out, "augmented", model, augmented);
  }

  /** Indices of the augmented copies, skipping the originals placed first by the augmenter. */
  private static int[] tail(Dataset raw, int copies) {
    int[] indices = new int[raw.size() * copies];
    for (int i = 0; i < indices.length; i++) {
      indices[i] = raw.size() + i;
    }
    return indices;
  }

  private static void report(PrintStream out, String name, Model model, Dataset raw) {
    Dataset x = model.pipeline().apply(raw);
    ConfusionMatrix m = Metrics.confusion(model.perceptron(), x, model.threshold());
    out.printf(
        Locale.ROOT,
        "%-9s images=%d accuracy=%.4f mse=%.5f errors=%d (3 as 8: %d, 8 as 3: %d)%n",
        name,
        m.total(),
        m.accuracy(),
        Metrics.mse(model.perceptron(), x),
        m.errors(),
        m.falsePositives(),
        m.falseNegatives());
  }
}
