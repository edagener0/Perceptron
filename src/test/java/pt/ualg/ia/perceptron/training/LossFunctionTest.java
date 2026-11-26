package pt.ualg.ia.perceptron.training;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

class LossFunctionTest {

  @Test
  void mseSignalIncludesTheSigmoidDerivative() {
    assertEquals((0.8 - 1) * 0.8 * 0.2, LossFunction.MSE.signal(0.8, 1), 1e-15);
  }

  @Test
  void crossEntropySignalIsTheError() {
    assertEquals(0.8, LossFunction.CROSS_ENTROPY.signal(0.8, 0), 1e-15);
  }

  @Test
  void identifiersRoundTrip() {
    assertEquals("cross-entropy", LossFunction.CROSS_ENTROPY.id());
    for (LossFunction loss : LossFunction.values()) {
      assertEquals(loss, LossFunction.fromId(" " + loss.id().toUpperCase() + " "));
    }
    assertThrows(IllegalArgumentException.class, () -> LossFunction.fromId("hinge"));
  }
}
