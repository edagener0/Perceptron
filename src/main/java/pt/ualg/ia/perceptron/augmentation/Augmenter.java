package pt.ualg.ia.perceptron.augmentation;

import java.util.Random;
import pt.ualg.ia.perceptron.data.Dataset;

/** Strategy that produces a randomly perturbed version of an image. */
@FunctionalInterface
public interface Augmenter {

  /** Augmenter that returns an unchanged copy of the image. */
  Augmenter NONE = (image, rng) -> image.clone();

  /**
   * Returns a randomly perturbed copy of an image.
   *
   * @param image image (not modified)
   * @param rng random number generator
   * @return augmented image with values in [0, 1]
   */
  double[] augment(double[] image, Random rng);

  /**
   * Builds a dataset with the original examples followed by {@code copies} augmented versions of
   * each of them.
   *
   * @param dataset original examples
   * @param copies number of augmented copies per example; 0 returns the originals
   * @param rng random number generator
   * @return dataset with {@code dataset.size() * (copies + 1)} examples
   * @throws IllegalArgumentException if {@code copies} is negative
   */
  default Dataset expand(Dataset dataset, int copies, Random rng) {
    if (copies < 0) {
      throw new IllegalArgumentException("copies must be >= 0: " + copies);
    }
    int n = dataset.size();
    double[][] x = new double[n * (copies + 1)][];
    double[] t = new double[x.length];
    for (int c = 0; c <= copies; c++) {
      for (int i = 0; i < n; i++) {
        double[] original = dataset.input(i);
        x[c * n + i] = c == 0 ? original : augment(original, rng);
        t[c * n + i] = dataset.target(i);
      }
    }
    return new Dataset(x, t);
  }
}
