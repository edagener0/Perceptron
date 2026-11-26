package pt.ualg.ia.perceptron.evaluation;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;
import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.model.Perceptron;

class MetricsTest {

  private final Perceptron identity = new Perceptron(new double[] {0, 100});

  @Test
  void computesMeanSquaredError() {
    Dataset d = new Dataset(new double[][] {{1}, {-1}}, new double[] {0, 0});
    double y1 = Perceptron.sigmoid(100);
    double y2 = Perceptron.sigmoid(-100);
    assertEquals((y1 * y1 + y2 * y2) / 2, Metrics.mse(identity, d), 1e-12);
    assertEquals(0.0, Metrics.mse(identity, new Dataset(new double[0][], new double[0])));
  }

  @Test
  void countsEveryOutcome() {
    Dataset d =
        new Dataset(new double[][] {{1}, {1}, {-1}, {-1}, {-1}}, new double[] {1, 0, 1, 0, 0});
    ConfusionMatrix m = Metrics.confusion(identity, d, 0.5);
    assertEquals(new ConfusionMatrix(1, 2, 1, 1), m);
  }
}
