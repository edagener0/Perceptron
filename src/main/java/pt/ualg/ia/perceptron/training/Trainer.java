package pt.ualg.ia.perceptron.training;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import pt.ualg.ia.perceptron.augmentation.Augmenter;
import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.data.Shuffling;
import pt.ualg.ia.perceptron.evaluation.Metrics;
import pt.ualg.ia.perceptron.model.Perceptron;
import pt.ualg.ia.perceptron.preprocessing.Pipeline;

/**
 * Trains a perceptron by mini-batch gradient descent with momentum and early stopping.
 *
 * <p>Every epoch draws {@link TrainingConfig#augmentedCopies()} new augmented copies of each
 * training image, preprocesses them, shuffles the result and performs one pass over it. After each
 * epoch the MSE is measured on the monitoring sets; the weights with the lowest validation MSE are
 * kept, and training stops after {@link TrainingConfig#patience()} epochs without improvement.
 *
 * <p>Instances are immutable and may be shared between threads.
 */
public final class Trainer {

  private final TrainingConfig config;
  private final Augmenter augmenter;
  private final Pipeline pipeline;

  /**
   * Creates a trainer.
   *
   * @param config hyperparameters
   * @param augmenter augmentation applied to the training images every epoch
   * @param pipeline preprocessing applied after augmentation
   */
  public Trainer(TrainingConfig config, Augmenter augmenter, Pipeline pipeline) {
    this.config = config;
    this.augmenter = augmenter;
    this.pipeline = pipeline;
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
   * Returns the preprocessing pipeline.
   *
   * @return pipeline
   */
  public Pipeline pipeline() {
    return pipeline;
  }

  /**
   * Runs one training.
   *
   * @param data training examples and monitoring sets
   * @param seed seed for weight initialisation, augmentation and shuffling
   * @return perceptron of the best epoch and the MSE history
   */
  public TrainingResult train(TrainingData data, long seed) {
    Random rng = new Random(seed);
    int inputs = data.validationMonitor().input(0).length;
    double[] w = new double[inputs + 1];
    for (int j = 0; j < w.length; j++) {
      w[j] = config.initScale() * (2 * rng.nextDouble() - 1);
    }
    double[] velocity = new double[w.length];
    double[] best = w.clone();
    List<Double> trainMse = new ArrayList<>();
    List<Double> validationMse = new ArrayList<>();
    trainMse.add(Metrics.mse(w, data.trainingMonitor()));
    validationMse.add(Metrics.mse(w, data.validationMonitor()));
    double bestMse = validationMse.get(0);
    int bestEpoch = 0;
    int epoch = 0;
    while (epoch < config.maxEpochs() && epoch - bestEpoch < config.patience()) {
      epoch++;
      Dataset epochData =
          pipeline.apply(augmenter.expand(data.training(), config.augmentedCopies(), rng));
      runEpoch(w, velocity, epochData, rng);
      trainMse.add(Metrics.mse(w, data.trainingMonitor()));
      double mse = Metrics.mse(w, data.validationMonitor());
      validationMse.add(mse);
      if (mse < bestMse - config.minDelta()) {
        bestMse = mse;
        bestEpoch = epoch;
        best = w.clone();
      }
    }
    TrainingHistory history =
        new TrainingHistory(toArray(trainMse), toArray(validationMse), bestEpoch);
    return new TrainingResult(new Perceptron(best), history, seed);
  }

  private void runEpoch(double[] w, double[] velocity, Dataset epochData, Random rng) {
    int[] order = Shuffling.permutation(epochData.size(), rng);
    double[] input = new double[epochData.inputSize()];
    double[] gradient = new double[w.length];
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
      for (int j = 0; j < w.length; j++) {
        double decay = j == 0 ? 0.0 : config.l2() * w[j];
        velocity[j] =
            config.momentum() * velocity[j] - config.learningRate() * (gradient[j] / size + decay);
        w[j] += velocity[j];
      }
    }
  }

  private static double[] toArray(List<Double> values) {
    double[] out = new double[values.size()];
    for (int i = 0; i < out.length; i++) {
      out[i] = values.get(i);
    }
    return out;
  }
}
