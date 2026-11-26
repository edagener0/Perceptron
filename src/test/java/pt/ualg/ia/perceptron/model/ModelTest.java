package pt.ualg.ia.perceptron.model;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;
import pt.ualg.ia.perceptron.preprocessing.Pipeline;

class ModelTest {

  private final Perceptron perceptron = new Perceptron(new double[] {-0.5, 1});

  @Test
  void clipsInputsAndThresholdsOutputs() {
    Model model = new Model(Pipeline.parse("none"), perceptron, 0.5);
    double[][] raw = {{2}, {0}};
    assertArrayEquals(
        new double[] {Perceptron.sigmoid(0.5), Perceptron.sigmoid(-0.5)}, model.outputs(raw));
    assertArrayEquals(new int[] {1, 0}, model.predict(raw));
  }

  @Test
  void rejectsThresholdsOutsideTheOpenUnitInterval() {
    Pipeline none = Pipeline.parse("none");
    assertThrows(IllegalArgumentException.class, () -> new Model(none, perceptron, 0));
    assertThrows(IllegalArgumentException.class, () -> new Model(none, perceptron, 1));
  }
}
