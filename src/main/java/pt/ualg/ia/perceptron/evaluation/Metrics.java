package pt.ualg.ia.perceptron.evaluation;

import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.model.Perceptron;

/** Error measures of a perceptron on a labelled dataset. */
public final class Metrics {

  private Metrics() {}

  /**
   * Mean squared error {@code (1/N) sum (g(z_i) - t_i)^2}.
   *
   * @param perceptron perceptron
   * @param dataset preprocessed examples
   * @return mean squared error, or 0 for an empty dataset
   */
  public static double mse(Perceptron perceptron, Dataset dataset) {
    return mse(perceptron.weights(), dataset);
  }

  /**
   * Mean squared error for a raw weight vector.
   *
   * @param weights bias followed by input weights
   * @param dataset preprocessed examples
   * @return mean squared error, or 0 for an empty dataset
   */
  public static double mse(double[] weights, Dataset dataset) {
    double[] input = new double[dataset.inputSize()];
    double sum = 0;
    for (int i = 0; i < dataset.size(); i++) {
      dataset.copyInput(i, input);
      double e = Perceptron.sigmoid(Perceptron.dot(weights, input)) - dataset.target(i);
      sum += e * e;
    }
    return dataset.size() == 0 ? 0 : sum / dataset.size();
  }

  /**
   * Confusion matrix of the thresholded outputs.
   *
   * @param perceptron perceptron
   * @param dataset preprocessed examples
   * @param threshold decision threshold
   * @return counts of each combination of predicted and true class
   */
  public static ConfusionMatrix confusion(
      Perceptron perceptron, Dataset dataset, double threshold) {
    int tp = 0;
    int tn = 0;
    int fp = 0;
    int fn = 0;
    double[] input = new double[dataset.inputSize()];
    for (int i = 0; i < dataset.size(); i++) {
      dataset.copyInput(i, input);
      boolean predicted = perceptron.classify(input, threshold) == 1;
      boolean actual = dataset.target(i) > 0.5;
      if (predicted && actual) {
        tp++;
      } else if (predicted) {
        fp++;
      } else if (actual) {
        fn++;
      } else {
        tn++;
      }
    }
    return new ConfusionMatrix(tp, tn, fp, fn);
  }
}
