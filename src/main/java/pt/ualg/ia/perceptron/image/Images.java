package pt.ualg.ia.perceptron.image;

/**
 * Low-level helpers shared by every component that manipulates the 20x20 digit images.
 *
 * <p>An image is a {@code double[400]} stored row by row: pixel (row {@code r}, column {@code c})
 * is at index {@code r * 20 + c}, and row 0 is the top of the image.
 */
public final class Images {

  /** Width and height of the images, in pixels. */
  public static final int SIDE = 20;

  /** Number of pixels per image. */
  public static final int SIZE = SIDE * SIDE;

  /** Geometric centre of the image, used as the pivot of rotations and scalings. */
  public static final double CENTER = (SIDE - 1) / 2.0;

  private Images() {}

  /**
   * Validates that an array is a well-formed image.
   *
   * @param image candidate image
   * @throws IllegalArgumentException if the image is {@code null} or does not have {@link #SIZE}
   *     values
   */
  public static void check(double[] image) {
    if (image == null || image.length != SIZE) {
      throw new IllegalArgumentException(
          "an image must have " + SIZE + " values, got " + (image == null ? "null" : image.length));
    }
  }

  /**
   * Returns a pixel value, treating every position outside the image as background (0).
   *
   * @param image image
   * @param row row index, may be outside the image
   * @param col column index, may be outside the image
   * @return pixel value or 0 outside the image
   */
  public static double pixel(double[] image, int row, int col) {
    return row < 0 || row >= SIDE || col < 0 || col >= SIDE ? 0.0 : image[row * SIDE + col];
  }

  /**
   * Samples an image at a real-valued position using bilinear interpolation.
   *
   * @param image image
   * @param row real-valued row
   * @param col real-valued column
   * @return interpolated value; positions outside the image count as 0
   */
  public static double bilinear(double[] image, double row, double col) {
    int r0 = (int) Math.floor(row);
    int c0 = (int) Math.floor(col);
    double fr = row - r0;
    double fc = col - c0;
    return (1 - fr) * (1 - fc) * pixel(image, r0, c0)
        + (1 - fr) * fc * pixel(image, r0, c0 + 1)
        + fr * (1 - fc) * pixel(image, r0 + 1, c0)
        + fr * fc * pixel(image, r0 + 1, c0 + 1);
  }

  /**
   * Clips a value to [0, 1].
   *
   * @param value value
   * @return {@code value} limited to the closed interval [0, 1]
   */
  public static double clip(double value) {
    return Math.min(1.0, Math.max(0.0, value));
  }

  /**
   * Returns a copy of a vector with every value clipped to [0, 1].
   *
   * @param values vector (not modified)
   * @return clipped copy
   */
  public static double[] clip(double[] values) {
    double[] out = new double[values.length];
    for (int k = 0; k < values.length; k++) {
      out[k] = clip(values[k]);
    }
    return out;
  }

  /**
   * Returns a copy of a matrix with every value clipped to [0, 1].
   *
   * @param rows matrix (not modified)
   * @return clipped copy
   */
  public static double[][] clip(double[][] rows) {
    double[][] out = new double[rows.length][];
    for (int i = 0; i < rows.length; i++) {
      out[i] = clip(rows[i]);
    }
    return out;
  }

  /**
   * Renders an image as text, one character per pixel, for quick debugging.
   *
   * @param image image
   * @return 20 lines of 20 characters using {@code " .:+#"} from dark to bright
   */
  public static String toAscii(double[] image) {
    check(image);
    final String levels = " .:+#";
    StringBuilder sb = new StringBuilder(SIZE + SIDE);
    for (int r = 0; r < SIDE; r++) {
      for (int c = 0; c < SIDE; c++) {
        double v = clip(image[r * SIDE + c]);
        sb.append(levels.charAt(Math.min(levels.length() - 1, (int) (v * levels.length()))));
      }
      sb.append('\n');
    }
    return sb.toString();
  }
}
