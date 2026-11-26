package pt.ualg.ia.perceptron.training;

import pt.ualg.ia.perceptron.model.Perceptron;

/**
 * Outcome of one training run.
 *
 * @param perceptron perceptron with the weights of the best epoch
 * @param history MSE evolution of the run
 * @param seed seed of the random number generator of the run
 */
public record TrainingResult(Perceptron perceptron, TrainingHistory history, long seed) {

  /**
   * Returns the validation MSE used to rank runs.
   *
   * @return lowest validation MSE of the run
   */
  public double validationMse() {
    return history.bestValidationMse();
  }
}
