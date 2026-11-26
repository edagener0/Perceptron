package pt.ualg.ia.perceptron.preprocessing;

import java.util.Arrays;
import java.util.Locale;
import pt.ualg.ia.perceptron.augmentation.Transforms;
import pt.ualg.ia.perceptron.image.Images;

/**
 * Deterministic image normalisations applied to every image before it reaches the perceptron, both
 * during training and when predicting.
 *
 * <p>They reduce the variability that a linear model cannot absorb: a single perceptron has one
 * weight per pixel, so a digit drawn one pixel to the side or slanted activates different weights.
 */
public enum PreprocessingStep {

  /** Replaces each pixel by the median of its 3x3 neighbourhood, removing isolated noise. */
  MEDIAN {
    @Override
    public double[] apply(double[] image) {
      Images.check(image);
      double[] out = new double[Images.SIZE];
      double[] window = new double[MEDIAN_WINDOW];
      for (int r = 0; r < Images.SIDE; r++) {
        for (int c = 0; c < Images.SIDE; c++) {
          int k = 0;
          for (int i = -1; i <= 1; i++) {
            for (int j = -1; j <= 1; j++) {
              window[k] = Images.pixel(image, r + i, c + j);
              k++;
            }
          }
          Arrays.sort(window);
          out[r * Images.SIDE + c] = window[MEDIAN_WINDOW / 2];
        }
      }
      return out;
    }
  },

  /**
   * Adaptive median filter: a pixel is replaced by the median of its 3x3 neighbourhood only when it
   * differs from that median by more than a tolerance. Isolated noise is removed while the pixels
   * of thin strokes, which agree with their neighbours along the stroke, are preserved.
   */
  DESPECKLE {
    @Override
    public double[] apply(double[] image) {
      double[] median = MEDIAN.apply(image);
      double[] out = new double[Images.SIZE];
      for (int k = 0; k < Images.SIZE; k++) {
        boolean outlier = Math.abs(image[k] - median[k]) > DESPECKLE_TOLERANCE;
        out[k] = outlier ? median[k] : image[k];
      }
      return out;
    }
  },

  /** Translates the digit so that its centre of mass lies on the centre of the image. */
  CENTER {
    @Override
    public double[] apply(double[] image) {
      Moments m = Moments.of(image);
      return resample(image, m, 0.0, 1.0);
    }
  },

  /**
   * Removes the slant of the digit (shear that makes the principal axis vertical) and centres it.
   *
   * <p>The slant is estimated from the second order central moments as {@code mu11 / mu02}.
   */
  DESKEW {
    @Override
    public double[] apply(double[] image) {
      Moments m = Moments.of(image);
      double skew = m.mu02() > Moments.EPSILON ? m.mu11() / m.mu02() : 0.0;
      return resample(image, m, skew, 1.0);
    }
  },

  /**
   * Removes the slant, centres the digit and rescales it so that its spread {@code sqrt(mu20 +
   * mu02)} equals a reference value, cancelling small changes of scale.
   */
  NORMALIZE {
    @Override
    public double[] apply(double[] image) {
      Moments m = Moments.of(image);
      double skew = m.mu02() > Moments.EPSILON ? m.mu11() / m.mu02() : 0.0;
      double zoom = m.spread() > Moments.EPSILON ? m.spread() / TARGET_SPREAD : 1.0;
      return resample(image, m, skew, zoom);
    }
  },

  /** Light Gaussian blur, which makes the input tolerant to sub-pixel shifts and thin strokes. */
  BLUR {
    @Override
    public double[] apply(double[] image) {
      return Transforms.gaussianBlur(image, BLUR_SIGMA);
    }
  };

  private static final int MEDIAN_WINDOW = 9;
  private static final double BLUR_SIGMA = 0.6;
  private static final double DESPECKLE_TOLERANCE = 0.6;
  private static final double TARGET_SPREAD = 4.95;

  /**
   * Applies this step to an image.
   *
   * @param image image with values in [0, 1] (not modified)
   * @return transformed image
   */
  public abstract double[] apply(double[] image);

  /**
   * Returns the lower-case name used on the command line and in model files.
   *
   * @return identifier, for example {@code "deskew"}
   */
  public String id() {
    return name().toLowerCase(Locale.ROOT);
  }

  /**
   * Finds a step by its identifier.
   *
   * @param id identifier, case insensitive
   * @return matching step
   * @throws IllegalArgumentException if no step has that identifier
   */
  public static PreprocessingStep fromId(String id) {
    for (PreprocessingStep step : values()) {
      if (step.id().equalsIgnoreCase(id.trim())) {
        return step;
      }
    }
    throw new IllegalArgumentException(
        "unknown preprocessing step '" + id + "', expected one of " + Arrays.toString(values()));
  }

  /**
   * Resamples the image so that its centre of mass moves to the image centre and the column offset
   * grows by {@code skew} pixels per row, cancelling a slant of the same amount. Distances from the
   * centre are multiplied by {@code zoom} when sampling, so a zoom above 1 shrinks the digit.
   */
  private static double[] resample(double[] image, Moments m, double skew, double zoom) {
    double[] out = new double[Images.SIZE];
    for (int r = 0; r < Images.SIDE; r++) {
      double dy = zoom * (r - Images.CENTER);
      for (int c = 0; c < Images.SIDE; c++) {
        double sourceRow = m.row() + dy;
        double sourceCol = m.col() + zoom * (c - Images.CENTER) + skew * dy;
        out[r * Images.SIDE + c] = Images.bilinear(image, sourceRow, sourceCol);
      }
    }
    return out;
  }
}
