package pt.ualg.ia.perceptron.data;

import java.util.Random;

/**
 * Immutable set of labelled examples: one input vector per row and one target in {0, 1} per row.
 *
 * <p>Arrays are defensively copied on construction and on access, so a dataset can be shared safely
 * between threads.
 *
 * @param inputs input vectors, one per example; all rows have the same length
 * @param targets targets, one per example
 */
public record Dataset(double[][] inputs, double[] targets) {

  /**
   * Creates a dataset after validating its shape.
   *
   * @throws IllegalArgumentException if the number of inputs and targets differ or the rows have
   *     different lengths
   */
  public Dataset {
    if (inputs.length != targets.length) {
      throw new IllegalArgumentException(
          "inputs has " + inputs.length + " rows but targets has " + targets.length);
    }
    double[][] copy = new double[inputs.length][];
    for (int i = 0; i < inputs.length; i++) {
      if (inputs[i].length != inputs[0].length) {
        throw new IllegalArgumentException("row " + i + " has a different number of columns");
      }
      copy[i] = inputs[i].clone();
    }
    inputs = copy;
    targets = targets.clone();
  }

  /**
   * Returns a copy of the input vectors.
   *
   * @return input vectors, one per example
   */
  @Override
  public double[][] inputs() {
    double[][] copy = new double[inputs.length][];
    for (int i = 0; i < inputs.length; i++) {
      copy[i] = inputs[i].clone();
    }
    return copy;
  }

  /**
   * Returns a copy of the targets.
   *
   * @return targets, one per example
   */
  @Override
  public double[] targets() {
    return targets.clone();
  }

  /**
   * Returns the number of examples.
   *
   * @return number of rows
   */
  public int size() {
    return targets.length;
  }

  /**
   * Returns the number of input values per example, or zero for an empty dataset.
   *
   * @return input vector length
   */
  public int inputSize() {
    return inputs.length == 0 ? 0 : inputs[0].length;
  }

  /**
   * Returns a copy of one input vector.
   *
   * @param index example index
   * @return input vector
   */
  public double[] input(int index) {
    return inputs[index].clone();
  }

  /**
   * Copies one input vector into a caller-owned buffer.
   *
   * @param index example index
   * @param destination buffer of at least {@link #inputSize()} values
   */
  public void copyInput(int index, double[] destination) {
    double[] input = inputs[index];
    System.arraycopy(input, 0, destination, 0, input.length);
  }

  /**
   * Returns one target.
   *
   * @param index example index
   * @return target in {0, 1}
   */
  public double target(int index) {
    return targets[index];
  }

  /**
   * Returns the examples at the given positions, in the given order.
   *
   * @param indices positions to select
   * @return new dataset with the selected examples
   */
  public Dataset select(int[] indices) {
    double[][] x = new double[indices.length][];
    double[] t = new double[indices.length];
    for (int i = 0; i < indices.length; i++) {
      x[i] = inputs[indices[i]];
      t[i] = targets[indices[i]];
    }
    return new Dataset(x, t);
  }

  /**
   * Splits the dataset into disjoint, randomized and class-stratified training and validation
   * parts.
   *
   * <p>Stratification keeps the 50/50 balance of threes and eights in both parts, which reduces the
   * variance of the validation estimate on a dataset of only 1000 examples.
   *
   * @param trainFraction fraction of each class used for training, in (0, 1)
   * @param rng random number generator
   * @return the two disjoint parts
   * @throws IllegalArgumentException if {@code trainFraction} is not in (0, 1)
   */
  public Split stratifiedSplit(double trainFraction, Random rng) {
    if (!(trainFraction > 0 && trainFraction < 1)) {
      throw new IllegalArgumentException("trainFraction must be in (0, 1): " + trainFraction);
    }
    int[] shuffled = Shuffling.permutation(size(), rng);
    int ones = 0;
    for (double t : targets) {
      ones += t > 0.5 ? 1 : 0;
    }
    int zeros = size() - ones;
    long trainZerosTarget = Math.round(zeros * trainFraction);
    long trainOnesTarget = Math.round(ones * trainFraction);
    int[] train = new int[(int) (trainZerosTarget + trainOnesTarget)];
    int[] validation = new int[size() - train.length];
    int trainCount = 0;
    int validationCount = 0;
    int zerosTaken = 0;
    int onesTaken = 0;
    for (int index : shuffled) {
      boolean toTrain;
      if (targets[index] > 0.5) {
        toTrain = onesTaken < trainOnesTarget;
        onesTaken++;
      } else {
        toTrain = zerosTaken < trainZerosTarget;
        zerosTaken++;
      }
      if (toTrain) {
        train[trainCount] = index;
        trainCount++;
      } else {
        validation[validationCount] = index;
        validationCount++;
      }
    }
    return new Split(select(train), select(validation));
  }

  /**
   * Returns a copy of this dataset with the examples in random order.
   *
   * @param rng random number generator
   * @return shuffled copy
   */
  public Dataset shuffled(Random rng) {
    return select(Shuffling.permutation(size(), rng));
  }

  /**
   * Concatenates two datasets with the same number of columns.
   *
   * @param other dataset appended after this one
   * @return new dataset with the rows of {@code this} followed by the rows of {@code other}
   */
  public Dataset concat(Dataset other) {
    double[][] x = new double[size() + other.size()][];
    double[] t = new double[x.length];
    for (int i = 0; i < size(); i++) {
      x[i] = inputs[i];
      t[i] = targets[i];
    }
    for (int i = 0; i < other.size(); i++) {
      x[size() + i] = other.inputs[i];
      t[size() + i] = other.targets[i];
    }
    return new Dataset(x, t);
  }

  /**
   * Training and validation parts of a dataset.
   *
   * @param training examples used to fit the weights
   * @param validation examples used for early stopping and model selection
   */
  public record Split(Dataset training, Dataset validation) {}
}
