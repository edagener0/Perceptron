package pt.ualg.ia.perceptron.data;

import java.util.Objects;
import java.util.Random;

/** Partitions original examples into disjoint folds while preserving both classes in each fold. */
public final class StratifiedFolds {

  private final Dataset data;
  private final int[] shuffled;
  private final int[] assignment;
  private final int count;

  /**
   * Assigns each original to exactly one test fold.
   *
   * @param data labelled originals
   * @param count number of test folds
   * @param rng random source for assigning originals
   * @throws IllegalArgumentException if fewer than two folds are requested or either class has
   *     fewer examples than there are folds
   */
  public StratifiedFolds(Dataset data, int count, Random rng) {
    if (count < 2) {
      throw new IllegalArgumentException("at least two folds are required");
    }
    double[] targets = data.targets();
    int positives = 0;
    for (double target : targets) {
      if (target > 0.5) {
        positives++;
      }
    }
    if (positives < count || targets.length - positives < count) {
      throw new IllegalArgumentException("each class must have at least one original per fold");
    }

    this.data = data;
    this.count = count;
    shuffled = Shuffling.permutation(targets.length, rng);
    assignment = new int[targets.length];
    int[] next = new int[2];
    for (int index : shuffled) {
      int label = targets[index] > 0.5 ? 1 : 0;
      assignment[index] = next[label] % count;
      next[label]++;
    }
  }

  /**
   * Builds one split from its test fold and the complementary set of originals.
   *
   * @param fold zero-based test fold
   * @return disjoint sets for the outer split
   * @throws IndexOutOfBoundsException if the fold index is invalid
   */
  public Dataset.Split split(int fold) {
    Objects.checkIndex(fold, count);
    int size = 0;
    for (int group : assignment) {
      if (group == fold) {
        size++;
      }
    }
    int[] train = new int[assignment.length - size];
    int[] test = new int[size];
    int trainCount = 0;
    int testCount = 0;
    for (int index : shuffled) {
      if (assignment[index] == fold) {
        test[testCount] = index;
        testCount++;
      } else {
        train[trainCount] = index;
        trainCount++;
      }
    }
    return new Dataset.Split(data.select(train), data.select(test));
  }
}
