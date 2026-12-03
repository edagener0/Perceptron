package pt.ualg.ia.perceptron.augmentation;

import java.util.Arrays;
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
    if (copies == 0) {
      return dataset;
    }
    int n = dataset.size();
    double[][] originals = dataset.inputs();
    double[] targets = dataset.targets();
    double[][] x = Arrays.copyOf(originals, n * (copies + 1));
    double[] t = Arrays.copyOf(targets, x.length);
    for (int c = 1; c <= copies; c++) {
      int offset = c * n;
      for (int i = 0; i < n; i++) {
        x[offset + i] = augment(originals[i], rng);
      }
      System.arraycopy(targets, 0, t, offset, n);
    }
    return new Dataset(x, t);
  }
}
