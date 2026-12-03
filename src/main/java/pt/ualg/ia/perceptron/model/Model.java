package pt.ualg.ia.perceptron.model;

import pt.ualg.ia.perceptron.image.Images;

/**
 * Deployable classifier over the 400 raw pixels in their original order.
 *
 * @param perceptron trained perceptron
 * @param threshold decision threshold in (0, 1)
 */
public record Model(Perceptron perceptron, double threshold) {

  /**
   * Creates a model after validating the input count and threshold.
   *
   * @throws IllegalArgumentException if the input count is not 400 or the threshold is outside (0,
   *     1)
   */
  public Model {
    if (perceptron.inputSize() != Images.SIZE) {
      throw new IllegalArgumentException("the image model requires " + Images.SIZE + " inputs");
    }
    if (!(threshold > 0 && threshold < 1)) {
      throw new IllegalArgumentException("threshold must be in (0, 1): " + threshold);
    }
  }

  /**
   * Computes the perceptron output for each raw image.
   *
   * @param rawImages images as read from a CSV file
   * @return outputs {@code g(z)} in [0, 1]
   */
  public double[] outputs(double[][] rawImages) {
    return perceptron.outputs(rawImages);
  }

  /**
   * Classifies each raw image.
   *
   * @param rawImages images as read from a CSV file
   * @return labels: 1 for digit 8 and 0 for digit 3
   */
  public int[] predict(double[][] rawImages) {
    int[] labels = new int[rawImages.length];
    for (int i = 0; i < labels.length; i++) {
      labels[i] = perceptron.classify(rawImages[i], threshold);
    }
    return labels;
  }
}
