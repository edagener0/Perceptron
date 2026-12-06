package pt.ualg.ia.perceptron.training;

import java.util.List;
import java.util.function.LongFunction;
import java.util.stream.LongStream;
import pt.ualg.ia.perceptron.model.Perceptron;

/**
 * Trains several perceptrons, each on its own training/validation split and with its own early
 * stopping, and combines them into one perceptron whose weights are the mean of theirs.
 *
 * <p>Because the output depends on the weights only through {@code z = w . x}, the mean of the
 * weights is again a single sigmoid unit with the same number of weights; at prediction time
 * nothing distinguishes it from a perceptron trained once. Averaging removes most of the variance
 * caused by the random initialisation, the random augmentations and the epoch chosen by early
 * stopping, and, since every member holds out a different part of the data, the average is
 * influenced by every training image.
 *
 * <p>Members are independent and trained in parallel.
 */
public final class AveragingTrainer {

  private final Trainer trainer;

  /**
   * Creates an averaging trainer.
   *
   * @param trainer trainer used for every member
   */
  public AveragingTrainer(Trainer trainer) {
    this.trainer = trainer;
  }

  /**
   * Trains {@code members} perceptrons with seeds {@code firstSeed, firstSeed + 1, ...} and
   * averages their weights.
   *
   * @param dataForSeed builds the training data of a member from its seed, typically by splitting
   *     the images with that seed
   * @param firstSeed seed of the first member
   * @param members number of members, at least 1
   * @return averaged perceptron and the results of the members, in seed order
   * @throws IllegalArgumentException if {@code members} is not positive
   */
  public AveragedResult train(LongFunction<TrainingData> dataForSeed, long firstSeed, int members) {
    if (members < 1) {
      throw new IllegalArgumentException("members must be >= 1: " + members);
    }
    List<TrainingResult> results =
        LongStream.range(firstSeed, firstSeed + members)
            .parallel()
            .mapToObj(seed -> trainer.train(dataForSeed.apply(seed), seed))
            .toList();
    return new AveragedResult(
        average(results.stream().map(TrainingResult::perceptron).toList()), results);
  }

  /**
   * Returns the perceptron whose weights are the element-wise mean of the given perceptrons.
   *
   * @param perceptrons perceptrons with the same number of inputs
   * @return averaged perceptron
   * @throws IllegalArgumentException if the list is empty or the sizes differ
   */
  public static Perceptron average(List<Perceptron> perceptrons) {
    if (perceptrons.isEmpty()) {
      throw new IllegalArgumentException("nothing to average");
    }
    double[] mean = new double[perceptrons.get(0).inputSize() + 1];
    for (Perceptron p : perceptrons) {
      double[] w = p.weights();
      if (w.length != mean.length) {
        throw new IllegalArgumentException("perceptrons have different numbers of inputs");
      }
      for (int j = 0; j < w.length; j++) {
        mean[j] += w[j] / perceptrons.size();
      }
    }
    return new Perceptron(mean);
  }

  /**
   * Outcome of an averaged training.
   *
   * @param perceptron perceptron with the mean weights of the members
   * @param members result of every member, in seed order
   */
  public record AveragedResult(Perceptron perceptron, List<TrainingResult> members) {

    /** Stores an unmodifiable copy of the member list. */
    public AveragedResult {
      members = List.copyOf(members);
    }
  }
}
