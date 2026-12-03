package pt.ualg.ia.perceptron.preprocessing;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Collectors;
import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.image.Images;

/**
 * Ordered sequence of preprocessing steps. Every image is clipped to [0, 1] first, then each step
 * is applied in order. The standalone shape projection uses the fixed image grid.
 *
 * @param steps steps applied in order; may be empty
 * @param shape whether to extract shape features directly from the image grid
 */
public record Pipeline(List<PreprocessingStep> steps, boolean shape) {

  /** Identifier of the empty pipeline. */
  public static final String NONE = "none";

  private static final String SHAPE = "shape-grid";

  /**
   * Creates a pipeline with an unmodifiable copy of the steps.
   *
   * @throws IllegalArgumentException if the standalone shape projection has image steps
   */
  public Pipeline {
    steps = List.copyOf(steps);
    if (shape && !steps.isEmpty()) {
      throw new IllegalArgumentException("shape-grid is a standalone pipeline");
    }
  }

  /**
   * Creates a pipeline whose output is an image.
   *
   * @param steps steps applied in order
   */
  public Pipeline(List<PreprocessingStep> steps) {
    this(steps, false);
  }

  /**
   * Parses a list of step identifiers separated by commas or plus signs, for example {@code
   * "median,deskew"}.
   *
   * @param spec specification. Use {@code "none"} or blank for the empty pipeline and {@code
   *     "shape-grid"} for features on a fixed grid
   * @return parsed pipeline
   * @throws IllegalArgumentException if a step is unknown
   */
  public static Pipeline parse(String spec) {
    String trimmed = spec.trim();
    if (SHAPE.equalsIgnoreCase(trimmed)) {
      return new Pipeline(List.of(), true);
    }
    List<PreprocessingStep> steps = new ArrayList<>();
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
   * @return preprocessed pixels or shape features
   */
  public double[] apply(double[] image) {
    double[] out = applyImage(image);
    return shape ? ShapeFeatures.extract(out) : out;
  }

  /**
   * Applies the pipeline to every row of a matrix.
   *
   * @param images raw images (not modified)
   * @return preprocessed inputs, one vector per image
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
    double[][] out = new double[dataset.size()][];
    double[] input = new double[dataset.inputSize()];
    for (int i = 0; i < out.length; i++) {
      dataset.copyInput(i, input);
      out[i] = apply(input);
    }
    return new Dataset(out, dataset.targets());
  }

  /**
   * Applies the image operations before any feature extraction.
   *
   * @param image raw image (not modified)
   * @return preprocessed image
   */
  public double[] applyImage(double[] image) {
    double[] out = Images.clip(image);
    for (PreprocessingStep step : steps) {
      out = step.apply(out);
    }
    return out;
  }

  /**
   * Returns the textual specification accepted by {@link #parse(String)}.
   *
   * @return comma-separated step identifiers, {@code "none"}, or {@code "shape-grid"}
   */
  @Override
  public String toString() {
    if (shape) {
      return SHAPE;
    }
    return steps.isEmpty()
        ? NONE
        : steps.stream().map(PreprocessingStep::id).collect(Collectors.joining(","));
  }
}
