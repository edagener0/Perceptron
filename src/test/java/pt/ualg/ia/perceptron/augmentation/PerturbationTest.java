package pt.ualg.ia.perceptron.augmentation;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;
import java.util.Random;
import org.junit.jupiter.api.Test;
import pt.ualg.ia.perceptron.TestData;

class PerturbationTest {

  @Test
  void eachScenarioCreatesReproducibleCopiesAndPreservesTheInput() {
    double[] image = TestData.rectangle(5, 6, 8, 5);
    double[] original = image.clone();
    for (Perturbation scenario : Perturbation.values()) {
      for (long seed : new long[] {0, 4096}) {
        double[] result = scenario.augment(image, new Random(seed));
        assertArrayEquals(result, scenario.augment(image, new Random(seed)), scenario.id());
        assertTrue(Arrays.stream(result).allMatch(p -> p >= 0 && p <= 1), scenario.id());
        assertFalse(Arrays.equals(original, result), scenario.id());
        assertArrayEquals(original, image, scenario.id());
      }
    }
  }
}
