package pt.ualg.ia.perceptron.evaluation;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

class ConfusionMatrixTest {

  @Test
  void derivesAccuracyAndErrors() {
    ConfusionMatrix m = new ConfusionMatrix(40, 50, 6, 4);
    assertEquals(100, m.total());
    assertEquals(0.9, m.accuracy(), 1e-12);
    assertEquals(10, m.errors());
  }

  @Test
  void emptyMatrixHasZeroAccuracy() {
    assertEquals(0.0, new ConfusionMatrix(0, 0, 0, 0).accuracy());
  }
}
