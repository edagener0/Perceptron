package pt.ualg.ia.perceptron.cli;

import java.io.IOException;
import java.io.PrintStream;
import java.nio.file.Path;
import java.util.Random;
import pt.ualg.ia.perceptron.augmentation.Perturbation;
import pt.ualg.ia.perceptron.augmentation.RandomAugmenter;
import pt.ualg.ia.perceptron.data.CsvFiles;
import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.data.ImageGridWriter;
import pt.ualg.ia.perceptron.model.ModelFile;
import pt.ualg.ia.perceptron.model.Perceptron;

/**
 * Writes PNG figures of original and augmented digits, of each kind of perturbation and of the
 * weights.
 */
final class PreviewCommand implements Command {

  private static final String USAGE =
      """
      preview    write PNG figures of the digits, augmented samples, perturbations and weights
        --data PATH              images (default data/dataset.csv)
        --labels PATH            labels (default data/labels.csv)
        --model PATH             model whose weights are drawn (default models/model-raw.properties)
        --output-dir PATH        destination folder (default reports/figures)
        --seed N                 augmentation seed (default 7)
      """;

  private static final int COLUMNS = 12;
  private static final int ZOOM = 4;
  private static final int PERTURBATION_COLUMNS = 8;

  /** Creates the command. */
  PreviewCommand() {
    // Stateless: options are parsed on each run.
  }

  @Override
  public String name() {
    return "preview";
  }

  @Override
  public String usage() {
    return USAGE;
  }

  @Override
  public void run(Arguments args, PrintStream out) throws IOException {
    Dataset raw =
        CsvFiles.readDataset(
            args.path("data", "data/dataset.csv"), args.path("labels", "data/labels.csv"));
    final Path model = args.path("model", ModelFile.DEFAULT_PATH);
    Path dir = args.path("output-dir", "reports/figures");
    Random rng = new Random(args.integer("seed", 7));
    args.rejectUnused();

    double[][] sample = raw.shuffled(rng).select(firstIndices(COLUMNS * 2)).inputs();
    double[][] augmented = new double[sample.length][];
    for (int i = 0; i < sample.length; i++) {
      augmented[i] = RandomAugmenter.standard().augment(sample[i], rng);
    }
    ImageGridWriter.writePng(dir.resolve("original.png"), sample, COLUMNS, ZOOM);
    ImageGridWriter.writePng(dir.resolve("augmented.png"), augmented, COLUMNS, ZOOM);
    writePerturbations(dir.resolve("perturbations.png"), sample, rng);
    if (model.toFile().isFile()) {
      writeWeights(dir.resolve("weights.png"), ModelFile.load(model).perceptron());
    }
    out.println("figures saved to " + dir);
  }

  /**
   * Draws one row per perturbation: the first {@value #PERTURBATION_COLUMNS} sampled digits, then
   * the same digits after each kind of perturbation, in the order of {@link Perturbation}.
   */
  private static void writePerturbations(Path path, double[][] sample, Random rng)
      throws IOException {
    Perturbation[] kinds = Perturbation.values();
    double[][] grid = new double[(kinds.length + 1) * PERTURBATION_COLUMNS][];
    System.arraycopy(sample, 0, grid, 0, PERTURBATION_COLUMNS);
    for (int c = 0; c < PERTURBATION_COLUMNS; c++) {
      for (int k = 0; k < kinds.length; k++) {
        grid[(k + 1) * PERTURBATION_COLUMNS + c] = kinds[k].augment(sample[c], rng);
      }
    }
    ImageGridWriter.writePng(path, grid, PERTURBATION_COLUMNS, ZOOM);
  }

  /** Draws the input weights rescaled to [0, 1]: dark favours digit 3, bright favours digit 8. */
  private static void writeWeights(Path path, Perceptron perceptron) throws IOException {
    double[] w = perceptron.weights();
    double max = 1e-12;
    for (int j = 1; j < w.length; j++) {
      max = Math.max(max, Math.abs(w[j]));
    }
    double[] image = new double[w.length - 1];
    for (int j = 1; j < w.length; j++) {
      image[j - 1] = 0.5 + 0.5 * w[j] / max;
    }
    ImageGridWriter.writePng(path, new double[][] {image}, 1, ZOOM * 3);
  }

  private static int[] firstIndices(int n) {
    int[] indices = new int[n];
    for (int i = 0; i < n; i++) {
      indices[i] = i;
    }
    return indices;
  }
}
