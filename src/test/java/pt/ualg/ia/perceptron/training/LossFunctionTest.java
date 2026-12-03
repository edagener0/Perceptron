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
  void smoothAccuracySignalPushesTowardsTheCorrectSide() {
    double k = LossFunction.SHARPNESS;
    double z = Math.log(0.8 / 0.2);
    double loss = 1 / (1 + Math.exp(k * z));
    assertEquals(-k * loss * (1 - loss), LossFunction.SMOOTH_ACCURACY.signal(0.8, 1), 1e-12);
    assertEquals(k * loss * (1 - loss), LossFunction.SMOOTH_ACCURACY.signal(0.2, 0), 1e-12);
    assertEquals(-k / 4, LossFunction.SMOOTH_ACCURACY.signal(0.5, 1), 1e-12);
    assertEquals(k / 4, LossFunction.SMOOTH_ACCURACY.signal(0.5, 0), 1e-12);
  }

  @Test
  void smoothAccuracyIsFlatWhenTheSigmoidSaturates() {
    assertEquals(0.0, LossFunction.SMOOTH_ACCURACY.signal(1.0, 0));
    assertEquals(0.0, LossFunction.SMOOTH_ACCURACY.signal(0.0, 1));
  }

  @Test
  void identifiersRoundTrip() {
    assertEquals("smooth-accuracy", LossFunction.SMOOTH_ACCURACY.id());
    assertEquals("cross-entropy", LossFunction.CROSS_ENTROPY.id());
    for (LossFunction loss : LossFunction.values()) {
      assertEquals(loss, LossFunction.fromId(" " + loss.id().toUpperCase() + " "));
    }
    assertThrows(IllegalArgumentException.class, () -> LossFunction.fromId("hinge"));
  }
}
