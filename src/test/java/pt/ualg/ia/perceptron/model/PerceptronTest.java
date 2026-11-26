package pt.ualg.ia.perceptron.model;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

class PerceptronTest {

  private final Perceptron perceptron = new Perceptron(new double[] {-1, 2, 0.5});

  @Test
  void sigmoidMatchesTheLogisticFunction() {
    assertEquals(0.5, Perceptron.sigmoid(0), 1e-15);
    assertEquals(1 / (1 + Math.exp(-2)), Perceptron.sigmoid(2), 1e-15);
    assertEquals(1 / (1 + Math.exp(3)), Perceptron.sigmoid(-3), 1e-15);
  }

  @Test
  void sigmoidDoesNotOverflow() {
    assertEquals(1.0, Perceptron.sigmoid(1000), 1e-15);
    assertEquals(0.0, Perceptron.sigmoid(-1000), 1e-15);
  }

  @Test
  void computesWeightedSumWithBias() {
    assertEquals(2, perceptron.inputSize());
    assertEquals(-1 + 2 * 3 + 0.5 * 4, perceptron.weightedSum(new double[] {3, 4}), 1e-12);
    assertEquals(Perceptron.sigmoid(7), perceptron.output(new double[] {3, 4}), 1e-12);
    assertArrayEquals(
        new double[] {Perceptron.sigmoid(-1), Perceptron.sigmoid(1)},
        perceptron.outputs(new double[][] {{0, 0}, {1, 0}}),
        1e-12);
  }

  @Test
  void classifiesWithThreshold() {
    assertEquals(1, perceptron.classify(new double[] {1, 0}, 0.5));
    assertEquals(0, perceptron.classify(new double[] {0, 0}, 0.5));
  }

  @Test
  void rejectsInvalidWeightsAndInputs() {
    assertThrows(IllegalArgumentException.class, () -> new Perceptron(new double[] {1}));
    assertThrows(
        IllegalArgumentException.class, () -> new Perceptron(new double[] {1, Double.NaN}));
    assertThrows(
        IllegalArgumentException.class, () -> perceptron.weightedSum(new double[] {1, 2, 3}));
  }

  @Test
  void weightsAreCopied() {
    double[] w = {0, 1};
    Perceptron p = new Perceptron(w);
    w[1] = 5;
    p.weights()[1] = 5;
    assertArrayEquals(new double[] {0, 1}, p.weights());
  }

  @Test
  void equalityDependsOnWeights() {
    Perceptron same = new Perceptron(new double[] {-1, 2, 0.5});
    assertEquals(perceptron, same);
    assertEquals(perceptron.hashCode(), same.hashCode());
    assertNotEquals(perceptron, new Perceptron(new double[] {-1, 2, 0.6}));
    assertNotEquals(perceptron, "perceptron");
    assertEquals("Perceptron[inputs=2]", perceptron.toString());
  }
}
