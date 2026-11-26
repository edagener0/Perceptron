package pt.ualg.ia.perceptron;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;
import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.image.Images;

/** Small synthetic datasets shared by the unit tests. */
public final class TestData {

  private TestData() {}

  /**
   * Returns an image with a filled rectangle.
   *
   * @param top first row
   * @param left first column
   * @param height number of rows
   * @param width number of columns
   * @return image with ones inside the rectangle and zeros elsewhere
   */
  public static double[] rectangle(int top, int left, int height, int width) {
    double[] image = new double[Images.SIZE];
    for (int r = top; r < top + height; r++) {
      for (int c = left; c < left + width; c++) {
        image[r * Images.SIDE + c] = 1.0;
      }
    }
    return image;
  }

  /**
   * Returns a linearly separable dataset: class 0 has a bar on the left half of the image and class
   * 1 a bar on the right half, at slightly random positions.
   *
   * @param perClass examples of each class
   * @param seed random seed
   * @return balanced dataset, class 0 first
   */
  public static Dataset bars(int perClass, long seed) {
    Random rng = new Random(seed);
    double[][] x = new double[2 * perClass][];
    double[] t = new double[2 * perClass];
    for (int i = 0; i < perClass; i++) {
      x[i] = rectangle(4 + rng.nextInt(4), 2 + rng.nextInt(3), 10, 3);
      x[perClass + i] = rectangle(4 + rng.nextInt(4), 14 + rng.nextInt(3), 10, 3);
      t[perClass + i] = 1.0;
    }
    return new Dataset(x, t);
  }

  /**
   * Writes a dataset as {@code dataset.csv} and {@code labels.csv} (digits 3 and 8).
   *
   * @param dir destination folder
   * @param dataset dataset to write
   * @return paths of the image file and of the label file
   * @throws IOException if a file cannot be written
   */
  public static Path[] writeCsv(Path dir, Dataset dataset) throws IOException {
    StringBuilder images = new StringBuilder();
    StringBuilder labels = new StringBuilder();
    for (int i = 0; i < dataset.size(); i++) {
      double[] row = dataset.input(i);
      for (int j = 0; j < row.length; j++) {
        images.append(j == 0 ? "" : ",").append(row[j]);
      }
      images.append('\n');
      labels.append(dataset.target(i) > 0.5 ? 8 : 3).append('\n');
    }
    Path x = dir.resolve("dataset.csv");
    Path y = dir.resolve("labels.csv");
    Files.writeString(x, images, StandardCharsets.UTF_8);
    Files.writeString(y, labels, StandardCharsets.UTF_8);
    return new Path[] {x, y};
  }
}
