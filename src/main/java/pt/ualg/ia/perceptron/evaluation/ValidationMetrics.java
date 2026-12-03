package pt.ualg.ia.perceptron.evaluation;

import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.model.Model;

/**
 * Validation results measured on the same weights that are saved for prediction.
 *
 * @param mse mean squared error on the standard validation set
 * @param originalAccuracy fraction of correct predictions on the held-out originals
 * @param mildAccuracy fraction correct on originals and mildly perturbed variants
 * @param standardAccuracy fraction correct on originals and variants at standard intensity
 */
public record ValidationMetrics(
    double mse, double originalAccuracy, double mildAccuracy, double standardAccuracy) {

  /**
   * Measures a model on three views of the same held-out originals.
   *
   * @param model classifier
   * @param original original validation images
   * @param mild originals and mild variants
   * @param standard originals and standard variants
   * @return error and accuracies used to describe the checkpoint
   */
  public static ValidationMetrics measure(
      Model model, Dataset original, Dataset mild, Dataset standard) {
    var perceptron = model.perceptron();
    double threshold = model.threshold();
    return new ValidationMetrics(
        Metrics.mse(perceptron, standard),
        Metrics.confusion(perceptron, original, threshold).accuracy(),
        Metrics.confusion(perceptron, mild, threshold).accuracy(),
        Metrics.confusion(perceptron, standard, threshold).accuracy());
  }
}
