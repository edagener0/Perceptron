package pt.ualg.ia.perceptron.data;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;
import java.util.HashSet;
import java.util.Random;
import java.util.Set;
import org.junit.jupiter.api.Test;

class StratifiedFoldsTest {

  @Test
  void eachOriginalIsTestedOnceWithBothClassesRepresented() {
    Dataset data =
        new Dataset(
            new double[][] {{0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {9}, {10}},
            new double[] {0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1});
    StratifiedFolds folds = new StratifiedFolds(data, 3, new Random(231));
    Set<Integer> tested = new HashSet<>();
    for (int i = 0; i < 3; i++) {
      Dataset.Split split = folds.split(i);
      assertEquals(data.size(), split.training().size() + split.validation().size());
      assertEquals(2, Arrays.stream(split.validation().targets()).filter(t -> t == 1).count());
      assertTrue(Arrays.stream(split.validation().targets()).anyMatch(t -> t == 0));
      Set<Integer> train = new HashSet<>();
      for (double[] image : split.training().inputs()) {
        train.add((int) image[0]);
      }
      for (double[] image : split.validation().inputs()) {
        assertFalse(train.contains((int) image[0]));
        assertTrue(tested.add((int) image[0]));
      }
    }
    assertEquals(data.size(), tested.size());
    assertThrows(IndexOutOfBoundsException.class, () -> folds.split(3));
  }

  @Test
  void rejectsFoldCountsIncompatibleWithTheClassSizes() {
    Dataset data =
        new Dataset(new double[][] {{0}, {1}, {2}, {3}, {4}}, new double[] {0, 0, 1, 1, 1});
    Random random = new Random(10);
    assertThrows(IllegalArgumentException.class, () -> new StratifiedFolds(data, 1, random));
    assertThrows(IllegalArgumentException.class, () -> new StratifiedFolds(data, 3, random));
    assertThrows(IllegalArgumentException.class, () -> new StratifiedFolds(data, 4, random));
  }
}
