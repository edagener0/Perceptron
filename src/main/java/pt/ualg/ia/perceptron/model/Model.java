package pt.ualg.ia.perceptron.model;

import pt.ualg.ia.perceptron.preprocessing.Pipeline;

/**
 * Deployable classifier: the preprocessing applied to raw images, the trained perceptron and the
 * decision threshold.
 *
 * @param pipeline preprocessing applied to each raw image
 * @param perceptron trained perceptron
 * @param threshold decision threshold in (0, 1)
 */
public record Model(Pipeline pipeline, Perceptron perceptron, double threshold) {

  /**
   * Creates a model after validating the threshold.
   *
   * @throws IllegalArgumentException if the threshold is not in (0, 1)
   */
  public Model {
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
    return perceptron.outputs(pipeline.apply(rawImages));
  }

  /**
   * Classifies each raw image.
   *
   * @param rawImages images as read from a CSV file
   * @return labels: 1 for digit 8 and 0 for digit 3
   */
  public int[] predict(double[][] rawImages) {
    double[] outputs = outputs(rawImages);
    int[] labels = new int[outputs.length];
    for (int i = 0; i < outputs.length; i++) {
      labels[i] = outputs[i] > threshold ? 1 : 0;
    }
    return labels;
  }
}
