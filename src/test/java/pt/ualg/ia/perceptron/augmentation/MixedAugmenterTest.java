package pt.ualg.ia.perceptron.augmentation;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

import java.util.Random;
import org.junit.jupiter.api.Test;
import pt.ualg.ia.perceptron.TestData;

class MixedAugmenterTest {

  @Test
  void delegatesEachRandomBandAndPreservesTheOriginal() {
    double[] image = TestData.rectangle(4, 5, 6, 8);
    double[] original = image.clone();
    RandomAugmenter[] expected = {
      RandomAugmenter.standard(), new RandomAugmenter(0.5, 0.5), new RandomAugmenter(0.82, 0.75)
    };
    Augmenter mixed = new MixedAugmenter(0.82, 0.75);
    for (int i = 0; i < expected.length; i++) {
      Random actualRandom = new Random(0);
      Random expectedRandom = new Random(0);
      for (int j = 0; j < i; j++) {
        actualRandom.nextDouble();
        expectedRandom.nextDouble();
      }
      expectedRandom.nextDouble();
      assertArrayEquals(
          expected[i].augment(original, expectedRandom), mixed.augment(image, actualRandom));
      assertArrayEquals(original, image);
    }
  }
}
