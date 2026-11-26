package pt.ualg.ia.perceptron.training;

import java.util.Comparator;
import java.util.List;
import java.util.stream.LongStream;

/**
 * Repeats training with different random seeds and keeps the perceptron with the lowest validation
 * MSE. Runs are independent and executed in parallel.
 */
public final class MultiStartTrainer {

  private final Trainer trainer;

  /**
   * Creates a multi-start trainer.
   *
   * @param trainer trainer used for every run
   */
  public MultiStartTrainer(Trainer trainer) {
    this.trainer = trainer;
  }

  /**
   * Runs {@code runs} trainings with seeds {@code firstSeed, firstSeed + 1, ...}.
   *
   * @param data training data shared by every run
   * @param firstSeed seed of the first run
   * @param runs number of runs, at least 1
   * @return results sorted by increasing validation MSE
   * @throws IllegalArgumentException if {@code runs} is not positive
   */
  public List<TrainingResult> trainAll(TrainingData data, long firstSeed, int runs) {
    if (runs < 1) {
      throw new IllegalArgumentException("runs must be >= 1: " + runs);
    }
    return LongStream.range(firstSeed, firstSeed + runs)
        .parallel()
        .mapToObj(seed -> trainer.train(data, seed))
        .sorted(Comparator.comparingDouble(TrainingResult::validationMse))
        .toList();
  }
}
