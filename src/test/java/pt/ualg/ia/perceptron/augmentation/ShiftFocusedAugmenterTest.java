package pt.ualg.ia.perceptron.augmentation;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

import java.util.Random;
import org.junit.jupiter.api.Test;
import pt.ualg.ia.perceptron.TestData;

class ShiftFocusedAugmenterTest {

  @Test
  void drawsFromBothBranchesWithoutChangingTheOriginal() {
    double[] image = TestData.rectangle(4, 5, 6, 8);
    double[] original = image.clone();
    Augmenter focused = new ShiftFocusedAugmenter(0.82, 0.75);
    assertMatches(focused, new MixedAugmenter(0.82, 0.75), image, 0);
    assertMatches(focused, Perturbation.SHIFT, image, 4096);
    assertArrayEquals(original, image);
  }

  private static void assertMatches(
      Augmenter focused, Augmenter expected, double[] image, long seed) {
    Random random = new Random(seed);
    random.nextDouble();
    assertArrayEquals(expected.augment(image, random), focused.augment(image, new Random(seed)));
  }
}
