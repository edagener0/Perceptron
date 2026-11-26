package pt.ualg.ia.perceptron.training;

import java.util.Locale;

/**
 * Loss minimised by gradient descent. Each constant provides the error signal {@code dL/dz}, the
 * derivative of the loss of one example with respect to the weighted sum {@code z}; the gradient
 * with respect to weight {@code wj} is that signal times {@code xj}.
 */
public enum LossFunction {

  /**
   * Squared error {@code (y - t)^2 / 2}, whose signal {@code (y - t) y (1 - y)} contains the
   * derivative of the sigmoid and therefore vanishes when the neuron saturates.
   */
  MSE {
    @Override
    public double signal(double output, double target) {
      return (output - target) * output * (1 - output);
    }
  },

  /**
   * Binary cross-entropy {@code -t ln y - (1 - t) ln(1 - y)}, whose signal {@code y - t} does not
   * vanish on confidently wrong outputs and usually converges faster.
   */
  CROSS_ENTROPY {
    @Override
    public double signal(double output, double target) {
      return output - target;
    }
  };

  /**
   * Derivative of the loss of one example with respect to the weighted sum.
   *
   * @param output perceptron output {@code y = g(z)}
   * @param target desired output {@code t} in {0, 1}
   * @return {@code dL/dz}
   */
  public abstract double signal(double output, double target);

  /**
   * Returns the identifier used on the command line.
   *
   * @return {@code "mse"} or {@code "cross-entropy"}
   */
  public String id() {
    return name().toLowerCase(Locale.ROOT).replace('_', '-');
  }

  /**
   * Finds a loss by its identifier.
   *
   * @param id identifier, case insensitive
   * @return matching loss
   * @throws IllegalArgumentException if no loss has that identifier
   */
  public static LossFunction fromId(String id) {
    for (LossFunction loss : values()) {
      if (loss.id().equalsIgnoreCase(id.trim())) {
        return loss;
      }
    }
    throw new IllegalArgumentException("unknown loss '" + id + "', expected mse or cross-entropy");
  }
}
