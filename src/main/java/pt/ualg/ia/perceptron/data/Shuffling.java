package pt.ualg.ia.perceptron.data;

import java.util.Random;

/** Random permutations used to shuffle and split datasets reproducibly. */
public final class Shuffling {

  private Shuffling() {}

  /**
   * Returns the indices {@code 0..n-1} in random order using the Fisher-Yates algorithm.
   *
   * @param n number of indices
   * @param rng random number generator; a fixed seed gives a reproducible permutation
   * @return shuffled indices
   */
  public static int[] permutation(int n, Random rng) {
    int[] idx = new int[n];
    for (int i = 0; i < n; i++) {
      idx[i] = i;
    }
    for (int i = n - 1; i > 0; i--) {
      int j = rng.nextInt(i + 1);
      int tmp = idx[i];
      idx[i] = idx[j];
      idx[j] = tmp;
    }
    return idx;
  }
}
