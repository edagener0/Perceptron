package pt.ualg.ia.perceptron.preprocessing;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Collectors;
import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.image.Images;

/**
 * Ordered sequence of preprocessing steps. Every image is clipped to [0, 1] first, then each step
 * is applied in order.
 *
 * @param steps steps applied in order; may be empty
 */
public record Pipeline(List<PreprocessingStep> steps) {

  /** Identifier of the empty pipeline. */
  public static final String NONE = "none";

  /** Creates a pipeline with an unmodifiable copy of the steps. */
  public Pipeline {
    steps = List.copyOf(steps);
  }

  /**
   * Parses a list of step identifiers separated by commas or plus signs, for example {@code
   * "median,deskew"}.
   *
   * @param spec specification; {@code "none"} or blank gives the empty pipeline
   * @return parsed pipeline
   * @throws IllegalArgumentException if a step is unknown
   */
  public static Pipeline parse(String spec) {
    List<PreprocessingStep> steps = new ArrayList<>();
    String trimmed = spec.trim();
    if (!trimmed.isEmpty() && !NONE.equalsIgnoreCase(trimmed)) {
      for (String id : trimmed.split("[,+]")) {
        steps.add(PreprocessingStep.fromId(id));
      }
    }
    return new Pipeline(steps);
  }

  /**
   * Applies the pipeline to one image.
   *
   * @param image raw image (not modified)
   * @return preprocessed image
   */
  public double[] apply(double[] image) {
    double[] out = Images.clip(image);
    for (PreprocessingStep step : steps) {
      out = step.apply(out);
    }
    return out;
  }

  /**
   * Applies the pipeline to every row of a matrix.
   *
   * @param images raw images (not modified)
   * @return preprocessed images
   */
  public double[][] apply(double[][] images) {
    double[][] out = new double[images.length][];
    for (int i = 0; i < images.length; i++) {
      out[i] = apply(images[i]);
    }
    return out;
  }

  /**
   * Applies the pipeline to the inputs of a dataset, keeping its targets.
   *
   * @param dataset raw dataset
   * @return dataset with preprocessed inputs
   */
  public Dataset apply(Dataset dataset) {
    return new Dataset(apply(dataset.inputs()), dataset.targets());
  }

  /**
   * Returns the textual specification accepted by {@link #parse(String)}.
   *
   * @return comma-separated step identifiers or {@code "none"}
   */
  @Override
  public String toString() {
    return steps.isEmpty()
        ? NONE
        : steps.stream().map(PreprocessingStep::id).collect(Collectors.joining(","));
  }
}
