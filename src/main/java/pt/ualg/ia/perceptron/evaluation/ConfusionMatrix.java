package pt.ualg.ia.perceptron.evaluation;

/**
 * Counts of a binary classification, where the positive class is digit 8.
 *
 * @param truePositives eights classified as eights
 * @param trueNegatives threes classified as threes
 * @param falsePositives threes classified as eights
 * @param falseNegatives eights classified as threes
 */
public record ConfusionMatrix(
    int truePositives, int trueNegatives, int falsePositives, int falseNegatives) {

  /**
   * Returns the number of classified examples.
   *
   * @return sum of the four counts
   */
  public int total() {
    return truePositives + trueNegatives + falsePositives + falseNegatives;
  }

  /**
   * Returns the fraction of correctly classified examples.
   *
   * @return accuracy in [0, 1], or 0 when there are no examples
   */
  public double accuracy() {
    return total() == 0 ? 0 : (double) (truePositives + trueNegatives) / total();
  }

  /**
   * Returns the number of misclassified examples.
   *
   * @return false positives plus false negatives
   */
  public int errors() {
    return falsePositives + falseNegatives;
  }
}
