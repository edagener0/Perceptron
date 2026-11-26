package pt.ualg.ia.perceptron.model;

import java.util.Arrays;

/**
 * Immutable single-neuron perceptron with a logistic (sigmoid) activation.
 *
 * <p>For an input {@code x = (x1, ..., xn)} and the constant input {@code x0 = 1}, the output is
 * {@code g(z)} with {@code z = w0 + w1 x1 + ... + wn xn} and {@code g(z) = 1 / (1 + e^-z)}. The
 * weight vector therefore has {@code n + 1} entries, the bias {@code w0} first.
 */
public final class Perceptron {

  /** Default decision threshold: outputs above it are classified as digit 8. */
  public static final double DEFAULT_THRESHOLD = 0.5;

  private final double[] weights;

  /**
   * Creates a perceptron with the given weights.
   *
   * @param weights bias followed by one weight per input (copied)
   * @throws IllegalArgumentException if there is no input weight or a weight is not finite
   */
  public Perceptron(double[] weights) {
    if (weights.length < 2) {
      throw new IllegalArgumentException("a perceptron needs a bias and at least one input weight");
    }
    for (double w : weights) {
      if (!Double.isFinite(w)) {
        throw new IllegalArgumentException("weights must be finite");
      }
    }
    this.weights = weights.clone();
  }

  /**
   * Logistic function {@code 1 / (1 + e^-z)}, evaluated without overflow for large {@code |z|}.
   *
   * @param z weighted sum
   * @return value in [0, 1]
   */
  public static double sigmoid(double z) {
    if (z >= 0) {
      return 1.0 / (1.0 + Math.exp(-z));
    }
    double e = Math.exp(z);
    return e / (1.0 + e);
  }

  /**
   * Returns the number of inputs, excluding the constant bias input.
   *
   * @return {@code n}
   */
  public int inputSize() {
    return weights.length - 1;
  }

  /**
   * Returns a copy of the weights, bias first.
   *
   * @return {@code (w0, w1, ..., wn)}
   */
  public double[] weights() {
    return weights.clone();
  }

  /**
   * Computes the weighted sum {@code z}.
   *
   * @param input input vector of length {@link #inputSize()}
   * @return {@code w0 + sum(wj xj)}
   * @throws IllegalArgumentException if the input has the wrong length
   */
  public double weightedSum(double[] input) {
    if (input.length != inputSize()) {
      throw new IllegalArgumentException(
          "expected " + inputSize() + " inputs but got " + input.length);
    }
    return dot(weights, input);
  }

  /**
   * Computes the output {@code g(z)}.
   *
   * @param input input vector
   * @return output in [0, 1], interpreted as the probability of digit 8
   */
  public double output(double[] input) {
    return sigmoid(weightedSum(input));
  }

  /**
   * Computes the outputs for several inputs.
   *
   * @param inputs input vectors
   * @return one output per input
   */
  public double[] outputs(double[][] inputs) {
    double[] out = new double[inputs.length];
    for (int i = 0; i < inputs.length; i++) {
      out[i] = output(inputs[i]);
    }
    return out;
  }

  /**
   * Classifies an input.
   *
   * @param input input vector
   * @param threshold decision threshold
   * @return 1 (digit 8) if {@code g(z) > threshold}, otherwise 0 (digit 3)
   */
  public int classify(double[] input, double threshold) {
    return output(input) > threshold ? 1 : 0;
  }

  /**
   * Computes {@code w0 + sum(wj xj)} for a raw weight array, without validation. Shared with the
   * trainer to avoid creating a perceptron per example.
   *
   * @param weights bias followed by input weights
   * @param input input vector with {@code weights.length - 1} values
   * @return weighted sum
   */
  public static double dot(double[] weights, double[] input) {
    double z = weights[0];
    for (int j = 0; j < input.length; j++) {
      z += weights[j + 1] * input[j];
    }
    return z;
  }

  @Override
  public boolean equals(Object other) {
    return other instanceof Perceptron p && Arrays.equals(weights, p.weights);
  }

  @Override
  public int hashCode() {
    return Arrays.hashCode(weights);
  }

  @Override
  public String toString() {
    return "Perceptron[inputs=" + inputSize() + "]";
  }
}
