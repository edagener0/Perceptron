package pt.ualg.ia.perceptron.training;

import java.util.Locale;
import pt.ualg.ia.perceptron.model.Perceptron;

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
  },

  /**
   * Smooth approximation of the classification error, {@code g(-k s z)} with {@code s = 2t - 1} and
   * sharpness {@code k = }{@value #SHARPNESS}. It tends to 1 for a wrong decision and to 0 for a
   * correct one, so minimising it pursues the accuracy directly: examples far on the correct side
   * of the decision boundary stop influencing the weights, which then concentrate on the examples
   * near the boundary. Its signal is {@code -k s L (1 - L)}, with {@code L} the loss of the
   * example.
   */
  SMOOTH_ACCURACY {
    @Override
    public double signal(double output, double target) {
      if (output <= 0 || output >= 1) {
        // Saturated sigmoid: z is too large to recover and the loss is flat there.
        return 0.0;
      }
      double z = Math.log(output) - Math.log1p(-output);
      double sign = target > 0.5 ? 1.0 : -1.0;
      double loss = Perceptron.sigmoid(-SHARPNESS * sign * z);
      return -SHARPNESS * sign * loss * (1 - loss);
    }
  };

  /** Sharpness {@code k} of {@link #SMOOTH_ACCURACY}. */
  static final double SHARPNESS = 4.0;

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
   * @return {@code "mse"}, {@code "cross-entropy"} or {@code "smooth-accuracy"}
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
    throw new IllegalArgumentException(
        "unknown loss '" + id + "', expected mse, cross-entropy or smooth-accuracy");
  }
}
