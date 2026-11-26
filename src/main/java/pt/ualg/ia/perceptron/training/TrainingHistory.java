package pt.ualg.ia.perceptron.training;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import pt.ualg.ia.perceptron.data.OutputFiles;

/**
 * Evolution of the training and validation MSE, one entry per epoch; entry 0 is measured before the
 * first update.
 *
 * @param trainingMse training MSE after each epoch
 * @param validationMse validation MSE after each epoch
 * @param bestEpoch epoch with the lowest validation MSE, whose weights were kept
 */
public record TrainingHistory(double[] trainingMse, double[] validationMse, int bestEpoch) {

  /**
   * Creates a history after validating its consistency.
   *
   * @throws IllegalArgumentException if the series are empty, have different lengths, or the best
   *     epoch is out of range
   */
  public TrainingHistory {
    if (trainingMse.length == 0 || trainingMse.length != validationMse.length) {
      throw new IllegalArgumentException("series must be non-empty and of equal length");
    }
    if (bestEpoch < 0 || bestEpoch >= trainingMse.length) {
      throw new IllegalArgumentException("bestEpoch out of range: " + bestEpoch);
    }
    trainingMse = trainingMse.clone();
    validationMse = validationMse.clone();
  }

  /**
   * Returns a copy of the training MSE series.
   *
   * @return training MSE per epoch
   */
  @Override
  public double[] trainingMse() {
    return trainingMse.clone();
  }

  /**
   * Returns a copy of the validation MSE series.
   *
   * @return validation MSE per epoch
   */
  @Override
  public double[] validationMse() {
    return validationMse.clone();
  }

  /**
   * Returns the number of epochs actually run.
   *
   * @return number of entries minus the initial one
   */
  public int epochs() {
    return trainingMse.length - 1;
  }

  /**
   * Returns the validation MSE of the kept weights.
   *
   * @return lowest validation MSE
   */
  public double bestValidationMse() {
    return validationMse[bestEpoch];
  }

  /**
   * Returns the training MSE of the kept weights.
   *
   * @return training MSE at the best epoch
   */
  public double bestTrainingMse() {
    return trainingMse[bestEpoch];
  }

  /**
   * Writes the history as CSV with columns {@code epoch,train_mse,validation_mse}.
   *
   * @param path output file; parent directories are created
   * @throws IOException if the file cannot be written
   */
  public void writeCsv(Path path) throws IOException {
    OutputFiles.prepare(path);
    try (BufferedWriter out = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
      out.write("epoch,train_mse,validation_mse\n");
      for (int e = 0; e < trainingMse.length; e++) {
        out.write(
            String.format(Locale.ROOT, "%d,%.8f,%.8f%n", e, trainingMse[e], validationMse[e]));
      }
    }
  }
}
