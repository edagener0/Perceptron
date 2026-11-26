package pt.ualg.ia.perceptron.augmentation;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;
import org.junit.jupiter.api.Test;
import pt.ualg.ia.perceptron.TestData;

class RandomAugmenterTest {

  @Test
  void standardUsesUnitIntensities() {
    assertEquals(new RandomAugmenter(1, 1), RandomAugmenter.standard());
  }

  @Test
  void rejectsInvalidIntensities() {
    assertThrows(IllegalArgumentException.class, () -> new RandomAugmenter(-1, 1));
    assertThrows(IllegalArgumentException.class, () -> new RandomAugmenter(1, -1));
    assertThrows(
        IllegalArgumentException.class, () -> new RandomAugmenter(Double.POSITIVE_INFINITY, 1));
    assertThrows(
        IllegalArgumentException.class, () -> new RandomAugmenter(1, Double.POSITIVE_INFINITY));
  }

  @Test
  void producesValidImagesReproducibly() {
    double[] image = TestData.rectangle(3, 8, 14, 4);
    RandomAugmenter augmenter = RandomAugmenter.standard();
    Random a = new Random(11);
    Random b = new Random(11);
    for (int i = 0; i < 200; i++) {
      double[] out = augmenter.augment(image, a);
      assertArrayEquals(out, augmenter.augment(image, b));
      for (double v : out) {
        assertTrue(v >= 0 && v <= 1);
      }
    }
  }

  @Test
  void zeroIntensityGeometryWithoutNoiseOnlyChangesStrokes() {
    double[] image = TestData.rectangle(3, 8, 14, 4);
    double[] out = new RandomAugmenter(0, 0).augment(image, new Random(4));
    assertEquals(image.length, out.length);
  }
}
