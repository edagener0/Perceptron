package pt.ualg.ia.perceptron.training;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.function.BooleanSupplier;
import pt.ualg.ia.perceptron.augmentation.Augmenter;
import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.data.Shuffling;
import pt.ualg.ia.perceptron.evaluation.Metrics;
import pt.ualg.ia.perceptron.model.Perceptron;

/**
 * Trains a perceptron by mini-batch gradient descent with momentum and early stopping.
 *
 * <p>Every epoch draws {@link TrainingConfig#augmentedCopies()} new augmented copies of each
 * training image, shuffles the result and performs one pass over it. The learning rate grows
 * linearly from zero during the first {@link TrainingConfig#warmupSteps()} updates. After each
 * epoch the MSE is measured on the monitoring sets; the weights with the lowest validation MSE are
 * kept, and training stops after {@link TrainingConfig#patience()} epochs without improvement.
 *
 * <p>Instances are immutable and may be shared between threads.
 */
public final class Trainer {

  private final TrainingConfig config;
  private final Augmenter augmenter;

  /**
   * Creates a trainer.
   *
   * @param config hyperparameters
   * @param augmenter augmentation applied to the training images every epoch
   */
  public Trainer(TrainingConfig config, Augmenter augmenter) {
    this.config = config;
    this.augmenter = augmenter;
  }

  /**
   * Returns the hyperparameters.
   *
   * @return configuration
   */
  public TrainingConfig config() {
    return config;
  }

  /**
   * Runs one training.
   *
   * @param data training examples and monitoring sets
   * @param seed seed for weight initialisation, augmentation and shuffling
   * @return perceptron of the best epoch and the MSE history
   */
  public TrainingResult train(TrainingData data, long seed) {
    return train(data, seed, () -> true);
  }

  /**
   * Trains until the configured limit, early stopping, or the end of the external budget.
   *
   * @param data training and validation examples
   * @param seed random seed for the run
   * @param permitted true while the caller permits starting another epoch
   * @return best available weights and the history of completed epochs
   */
  public TrainingResult train(TrainingData data, long seed, BooleanSupplier permitted) {
    Random rng = new Random(seed);
    int inputs = data.training().inputSize();
    double[] w = new double[inputs + 1];
    for (int j = 0; j < w.length; j++) {
      w[j] = config.initScale() * (2 * rng.nextDouble() - 1);
    }
    double[] velocity = new double[w.length];
    double[] averaged = config.averaging() == 0 ? w : w.clone();
    double[] input = new double[inputs];
    double[] gradient = new double[w.length];
    double[] best = w.clone();
    long[] step = new long[1];
    List<Double> trainMse = new ArrayList<>();
    List<Double> validationMse = new ArrayList<>();
    trainMse.add(Metrics.mse(w, data.trainingMonitor()));
    validationMse.add(Metrics.mse(w, data.validationMonitor()));
    double bestMse = validationMse.get(0);
    int bestEpoch = 0;
    int epoch = 0;
    while (epoch < config.maxEpochs()
        && epoch - bestEpoch < config.patience()
        && permitted.getAsBoolean()) {
      epoch++;
      Dataset epochData = augmenter.expand(data.training(), config.augmentedCopies(), rng);
      runEpoch(w, velocity, averaged, input, gradient, epochData, rng, step);
      trainMse.add(Metrics.mse(averaged, data.trainingMonitor()));
      double mse = Metrics.mse(averaged, data.validationMonitor());
      validationMse.add(mse);
      if (mse < bestMse - config.minDelta()) {
        bestMse = mse;
        bestEpoch = epoch;
        best = averaged.clone();
      }
    }
    TrainingHistory history =
        new TrainingHistory(toArray(trainMse), toArray(validationMse), bestEpoch);
    return new TrainingResult(new Perceptron(best), history, seed);
  }

  private void runEpoch(
      double[] w,
      double[] velocity,
      double[] averaged,
      double[] input,
      double[] gradient,
      Dataset epochData,
      Random rng,
      long[] step) {
    int[] order = Shuffling.permutation(epochData.size(), rng);
    double updateFraction = 1 - config.averaging();
    for (int start = 0; start < order.length; start += config.batchSize()) {
      int end = Math.min(order.length, start + config.batchSize());
      Arrays.fill(gradient, 0.0);
      for (int b = start; b < end; b++) {
        int example = order[b];
        epochData.copyInput(example, input);
        double y = Perceptron.sigmoid(Perceptron.dot(w, input));
        double signal = config.loss().signal(y, epochData.target(example));
        gradient[0] += signal;
        for (int j = 0; j < input.length; j++) {
          gradient[j + 1] += signal * input[j];
        }
      }
      int size = end - start;
      double rate = config.learningRate() * warmupFactor(step[0]);
      step[0]++;
      for (int j = 0; j < w.length; j++) {
        double decay = j == 0 ? 0.0 : config.l2() * w[j];
        velocity[j] = config.momentum() * velocity[j] - rate * (gradient[j] / size + decay);
        w[j] += velocity[j];
      }
      if (config.averaging() > 0) {
        for (int j = 0; j < w.length; j++) {
          averaged[j] += updateFraction * (w[j] - averaged[j]);
        }
      }
    }
  }

  /**
   * Fraction of the learning rate used at a given update: it grows linearly during the warm-up and
   * is 1 afterwards. Small first steps keep the sigmoid from saturating on one class before the
   * weights have any structure.
   */
  private double warmupFactor(long update) {
    return update >= config.warmupSteps() ? 1.0 : (update + 1.0) / config.warmupSteps();
  }

  private static double[] toArray(List<Double> values) {
    double[] out = new double[values.size()];
    for (int i = 0; i < out.length; i++) {
      out[i] = values.get(i);
    }
    return out;
  }
}
