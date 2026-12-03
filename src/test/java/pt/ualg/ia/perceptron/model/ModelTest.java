package pt.ualg.ia.perceptron.model;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

class ModelTest {

  private static Perceptron firstPixelPerceptron() {
    double[] weights = new double[401];
    weights[0] = -0.5;
    weights[1] = 1;
    return new Perceptron(weights);
  }

  @Test
  void usesTheExactPixelsAndThresholdsOutputs() {
    double[][] raw = {new double[400], new double[400], new double[400]};
    raw[0][0] = 2;
    raw[1][0] = -0.2;
    raw[2][0] = 0.5;
    Model model = new Model(firstPixelPerceptron(), 0.5);
    assertArrayEquals(
        new double[] {Perceptron.sigmoid(1.5), Perceptron.sigmoid(-0.7), 0.5}, model.outputs(raw));
    assertArrayEquals(new int[] {1, 0, 0}, model.predict(raw));
  }

  @Test
  void rejectsThresholdsOutsideTheOpenUnitInterval() {
    assertThrows(IllegalArgumentException.class, () -> new Model(firstPixelPerceptron(), 0));
    assertThrows(IllegalArgumentException.class, () -> new Model(firstPixelPerceptron(), 1));
  }

  @Test
  void rejectsModelsWithTheWrongInputCount() {
    var tooSmall = new Perceptron(new double[] {0, 1});
    assertThrows(IllegalArgumentException.class, () -> new Model(tooSmall, 0.5));
  }
}
