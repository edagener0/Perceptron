package pt.ualg.ia.perceptron.training;

import java.util.Random;
import pt.ualg.ia.perceptron.augmentation.Augmenter;
import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.preprocessing.Pipeline;

/**
 * Data needed by a training run.
 *
 * <p>The training images are kept raw so that fresh augmentations can be drawn every epoch. The two
 * monitoring sets are fixed and already preprocessed: each contains the original images plus a
 * fixed number of augmented copies, so that the reported MSE reflects the noisy and transformed
 * digits of the evaluation set and is comparable between epochs and runs.
 *
 * @param training raw training examples
 * @param trainingMonitor preprocessed set on which the training MSE is measured
 * @param validationMonitor preprocessed set on which the validation MSE is measured
 */
public record TrainingData(Dataset training, Dataset trainingMonitor, Dataset validationMonitor) {

  /**
   * Builds the training data from a split.
   *
   * @param split disjoint training and validation examples
   * @param augmenter augmentation used for the monitoring sets
   * @param pipeline preprocessing applied to the monitoring sets
   * @param monitorCopies augmented copies of each example added to the monitoring sets
   * @param seed seed of the monitoring augmentation
   * @return training data
   */
  public static TrainingData of(
      Dataset.Split split, Augmenter augmenter, Pipeline pipeline, int monitorCopies, long seed) {
    Random rng = new Random(seed);
    Dataset trainMonitor = augmenter.expand(split.training(), monitorCopies, rng);
    Dataset validationMonitor = augmenter.expand(split.validation(), monitorCopies, rng);
    return new TrainingData(
        split.training(), pipeline.apply(trainMonitor), pipeline.apply(validationMonitor));
  }
}
