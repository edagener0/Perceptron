package pt.ualg.ia.perceptron.data;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.Arrays;
import java.util.HashSet;
import java.util.Random;
import java.util.Set;
import org.junit.jupiter.api.Test;
import pt.ualg.ia.perceptron.TestData;

class DatasetTest {

  private static Dataset small() {
    return new Dataset(new double[][] {{1, 2}, {3, 4}, {5, 6}}, new double[] {0, 1, 1});
  }

  @Test
  void rejectsInconsistentShapes() {
    assertThrows(
        IllegalArgumentException.class,
        () -> new Dataset(new double[][] {{1}, {2}}, new double[] {0}));
    assertThrows(
        IllegalArgumentException.class,
        () -> new Dataset(new double[][] {{1}, {2, 3}}, new double[] {0, 1}));
  }

  @Test
  void copiesArraysDefensively() {
    double[][] x = {{1, 2}};
    double[] t = {1};
    Dataset d = new Dataset(x, t);
    x[0][0] = 9;
    t[0] = 0;
    assertEquals(1, d.inputs()[0][0]);
    assertEquals(1, d.targets()[0]);
    d.inputs()[0][0] = 7;
    d.input(0)[0] = 7;
    d.targets()[0] = 7;
    assertEquals(1, d.input(0)[0]);
    assertEquals(1, d.target(0));
    assertNotSame(d.inputs(), d.inputs());
  }

  @Test
  void selectsRowsInOrder() {
    Dataset d = small().select(new int[] {2, 0});
    assertEquals(2, d.size());
    assertArrayEquals(new double[] {5, 6}, d.input(0));
    assertArrayEquals(new double[] {1, 0}, d.targets());
  }

  @Test
  void concatenatesDatasets() {
    Dataset d = small().concat(small());
    assertEquals(6, d.size());
    assertArrayEquals(new double[] {5, 6}, d.input(5));
    assertEquals(1, d.target(4));
  }

  @Test
  void shuffleKeepsTheSameExamples() {
    Dataset d = TestData.bars(10, 1);
    Dataset s = d.shuffled(new Random(3));
    assertEquals(d.size(), s.size());
    assertEquals(Arrays.stream(d.targets()).sum(), Arrays.stream(s.targets()).sum(), 1e-12);
  }

  @Test
  void stratifiedSplitIsDisjointAndBalanced() {
    double[][] x = new double[100][];
    double[] t = new double[100];
    for (int i = 0; i < 100; i++) {
      x[i] = new double[] {i};
      t[i] = i % 2;
    }
    Dataset.Split split = new Dataset(x, t).stratifiedSplit(0.8, new Random(5));
    assertEquals(80, split.training().size());
    assertEquals(20, split.validation().size());
    assertEquals(40, Arrays.stream(split.training().targets()).sum(), 1e-12);
    assertEquals(10, Arrays.stream(split.validation().targets()).sum(), 1e-12);
    Set<Double> ids = new HashSet<>();
    for (double[] row : split.training().inputs()) {
      ids.add(row[0]);
    }
    for (double[] row : split.validation().inputs()) {
      ids.add(row[0]);
    }
    assertEquals(100, ids.size());
  }

  @Test
  void stratifiedSplitRejectsInvalidFractions() {
    Dataset d = small();
    Random rng = new Random(1);
    assertThrows(IllegalArgumentException.class, () -> d.stratifiedSplit(0, rng));
    assertThrows(IllegalArgumentException.class, () -> d.stratifiedSplit(1, rng));
    assertThrows(IllegalArgumentException.class, () -> d.stratifiedSplit(Double.NaN, rng));
  }
}
