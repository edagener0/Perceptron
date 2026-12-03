package pt.ualg.ia.perceptron.model;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Locale;
import java.util.Properties;
import pt.ualg.ia.perceptron.evaluation.ValidationMetrics;

/**
 * Saves and loads models as a small, human-readable properties file, so that predictions on the
 * evaluation set can be produced without retraining.
 */
public final class ModelFile {

  /** Path of the supplied raw-pixel model, relative to the project root. */
  public static final String DEFAULT_PATH = "models/model-raw.properties";

  private static final String INPUT_FORMAT = "input-format";
  private static final String RAW_PIXELS = "raw-pixels-v1";

  /** Property holding the decision threshold. */
  static final String THRESHOLD = "threshold";

  /** Property holding the comma-separated weights, bias first. */
  static final String WEIGHTS = "weights";

  private ModelFile() {}

  /**
   * Writes a model.
   *
   * @param path destination file; parent directories are created
   * @param model model to save
   * @throws IOException if the file cannot be written
   */
  public static void save(Path path, Model model) throws IOException {
    save(path, model, null);
  }

  /**
   * Atomically publishes the weights and validation results in one file.
   *
   * @param path destination file
   * @param model model to save
   * @param metrics validation results for the same weights, or null if unavailable
   * @throws IOException if the file cannot be written or replaced atomically
   */
  public static void save(Path path, Model model, ValidationMetrics metrics) throws IOException {
    Path target = path.toAbsolutePath();
    Path directory = target.getParent();
    if (directory == null) {
      throw new IllegalArgumentException("expected a model file within a directory: " + path);
    }
    Files.createDirectories(directory);
    Path pending = Files.createTempFile(directory, ".model-", ".tmp");
    try {
      write(pending, model, metrics);
      Files.move(
          pending, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
    } finally {
      Files.deleteIfExists(pending);
    }
  }

  private static void write(Path path, Model model, ValidationMetrics metrics) throws IOException {
    double[] w = model.perceptron().weights();
    StringBuilder weights = new StringBuilder();
    for (int j = 0; j < w.length; j++) {
      weights.append(j == 0 ? "" : ",").append(w[j]);
    }
    try (BufferedWriter out = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
      out.write("# Sigmoid perceptron for digits 3 (0) and 8 (1); weights are w0 (bias), w1..wn\n");
      out.write(INPUT_FORMAT + "=" + RAW_PIXELS + "\n");
      out.write(THRESHOLD + "=" + model.threshold() + "\n");
      out.write(WEIGHTS + "=" + weights + "\n");
      if (metrics != null) {
        out.write(String.format(Locale.ROOT, "validation.mse=%.10f%n", metrics.mse()));
        out.write(
            String.format(
                Locale.ROOT,
                "validation.original_percent=%.4f%n",
                100 * metrics.originalAccuracy()));
        out.write(
            String.format(
                Locale.ROOT, "validation.mild_percent=%.4f%n", 100 * metrics.mildAccuracy()));
        out.write(
            String.format(
                Locale.ROOT,
                "validation.standard_percent=%.4f%n",
                100 * metrics.standardAccuracy()));
      }
    }
  }

  /**
   * Reads a model written by {@link #save(Path, Model)}.
   *
   * @param path model file
   * @return loaded model
   * @throws IOException if the file cannot be read
   * @throws IllegalArgumentException if a property is missing or malformed
   */
  public static Model load(Path path) throws IOException {
    Properties p = new Properties();
    try (BufferedReader in = Files.newBufferedReader(path, StandardCharsets.UTF_8)) {
      p.load(in);
    }
    try {
      if (!RAW_PIXELS.equals(required(p, INPUT_FORMAT))) {
        throw new IllegalArgumentException(path + ": expected a raw-pixel model");
      }
      String[] parts = required(p, WEIGHTS).split(",", -1);
      double[] w = new double[parts.length];
      for (int j = 0; j < parts.length; j++) {
        w[j] = Double.parseDouble(parts[j].trim());
      }
      return new Model(new Perceptron(w), Double.parseDouble(required(p, THRESHOLD)));
    } catch (NumberFormatException e) {
      throw new IllegalArgumentException(path + ": malformed number", e);
    }
  }

  private static String required(Properties p, String key) {
    String value = p.getProperty(key);
    if (value == null) {
      throw new IllegalArgumentException("missing property '" + key + "'");
    }
    return value;
  }
}
