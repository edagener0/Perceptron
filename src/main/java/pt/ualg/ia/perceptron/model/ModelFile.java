package pt.ualg.ia.perceptron.model;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Properties;
import pt.ualg.ia.perceptron.data.OutputFiles;
import pt.ualg.ia.perceptron.preprocessing.Pipeline;

/**
 * Saves and loads models as a small, human-readable properties file, so that predictions on the
 * evaluation set can be produced without retraining.
 */
public final class ModelFile {

  /** Path of the supplied fixed-grid model, relative to the project root. */
  public static final String DEFAULT_PATH = "models/model-shape.properties";

  /** Property holding the preprocessing pipeline specification. */
  static final String PIPELINE = "pipeline";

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
    OutputFiles.prepare(path);
    double[] w = model.perceptron().weights();
    StringBuilder weights = new StringBuilder();
    for (int j = 0; j < w.length; j++) {
      weights.append(j == 0 ? "" : ",").append(w[j]);
    }
    try (BufferedWriter out = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
      out.write("# Sigmoid perceptron for digits 3 (0) and 8 (1); weights are w0 (bias), w1..wn\n");
      out.write(PIPELINE + "=" + model.pipeline() + "\n");
      out.write(THRESHOLD + "=" + model.threshold() + "\n");
      out.write(WEIGHTS + "=" + weights + "\n");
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
      String[] parts = required(p, WEIGHTS).split(",");
      double[] w = new double[parts.length];
      for (int j = 0; j < parts.length; j++) {
        w[j] = Double.parseDouble(parts[j].trim());
      }
      return new Model(
          Pipeline.parse(required(p, PIPELINE)),
          new Perceptron(w),
          Double.parseDouble(required(p, THRESHOLD)));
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
