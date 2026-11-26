package pt.ualg.ia.perceptron.augmentation;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.Random;
import org.junit.jupiter.api.Test;
import pt.ualg.ia.perceptron.TestData;
import pt.ualg.ia.perceptron.data.Dataset;

class AugmenterTest {

  @Test
  void noneReturnsCopy() {
    double[] image = TestData.rectangle(1, 1, 3, 3);
    double[] copy = Augmenter.NONE.augment(image, new Random(1));
    assertArrayEquals(image, copy);
    assertNotSame(image, copy);
  }

  @Test
  void expandPlacesOriginalsFirstAndCopiesTargets() {
    Dataset d = TestData.bars(3, 1);
    Dataset expanded = Augmenter.NONE.expand(d, 2, new Random(1));
    assertEquals(18, expanded.size());
    for (int c = 0; c < 3; c++) {
      for (int i = 0; i < d.size(); i++) {
        assertArrayEquals(d.input(i), expanded.input(c * d.size() + i));
        assertEquals(d.target(i), expanded.target(c * d.size() + i));
      }
    }
  }

  @Test
  void expandWithoutCopiesReturnsTheOriginals() {
    Dataset d = TestData.bars(2, 1);
    assertEquals(d.size(), Augmenter.NONE.expand(d, 0, new Random(1)).size());
  }

  @Test
  void expandRejectsNegativeCopies() {
    Dataset d = TestData.bars(1, 1);
    assertThrows(IllegalArgumentException.class, () -> Augmenter.NONE.expand(d, -1, new Random()));
  }
}
