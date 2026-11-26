package pt.ualg.ia.perceptron.data;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.Arrays;
import java.util.Random;
import org.junit.jupiter.api.Test;

class ShufflingTest {

  @Test
  void returnsPermutation() {
    int[] p = Shuffling.permutation(50, new Random(1));
    int[] sorted = p.clone();
    Arrays.sort(sorted);
    for (int i = 0; i < sorted.length; i++) {
      assertEquals(i, sorted[i]);
    }
  }

  @Test
  void isReproducibleWithTheSameSeed() {
    assertArrayEquals(
        Shuffling.permutation(30, new Random(9)), Shuffling.permutation(30, new Random(9)));
    assertEquals(0, Shuffling.permutation(0, new Random(1)).length);
  }
}
