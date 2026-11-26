package pt.ualg.ia.perceptron.preprocessing;

import pt.ualg.ia.perceptron.image.Images;

/**
 * Centre of mass and second order central moments of an image.
 *
 * <p>Pixels darker than {@link #FLOOR} are ignored and the others are weighted by their excess over
 * it, so that low-intensity background noise does not pull the centre of mass towards the middle of
 * the image. An empty image has its centre of mass at the image centre.
 *
 * @param row row of the centre of mass
 * @param col column of the centre of mass
 * @param mu11 mixed central moment, normalised by the mass
 * @param mu02 vertical central moment (variance of the row), normalised by the mass
 * @param mu20 horizontal central moment (variance of the column), normalised by the mass
 */
record Moments(double row, double col, double mu11, double mu02, double mu20) {

  /** Intensity below which a pixel is treated as background when computing moments. */
  static final double FLOOR = 0.1;

  /** Smallest mass or variance treated as non-zero. */
  static final double EPSILON = 1e-9;

  /**
   * Computes the moments of an image.
   *
   * @param image image
   * @return moments; an image without foreground has its centre at the image centre
   */
  static Moments of(double[] image) {
    Images.check(image);
    double mass = 0;
    double sumRow = 0;
    double sumCol = 0;
    for (int r = 0; r < Images.SIDE; r++) {
      for (int c = 0; c < Images.SIDE; c++) {
        double w = weight(image[r * Images.SIDE + c]);
        mass += w;
        sumRow += w * r;
        sumCol += w * c;
      }
    }
    if (mass < EPSILON) {
      return new Moments(Images.CENTER, Images.CENTER, 0, 0, 0);
    }
    double row = sumRow / mass;
    double col = sumCol / mass;
    double mu11 = 0;
    double mu02 = 0;
    double mu20 = 0;
    for (int r = 0; r < Images.SIDE; r++) {
      for (int c = 0; c < Images.SIDE; c++) {
        double w = weight(image[r * Images.SIDE + c]);
        mu11 += w * (r - row) * (c - col);
        mu02 += w * (r - row) * (r - row);
        mu20 += w * (c - col) * (c - col);
      }
    }
    return new Moments(row, col, mu11 / mass, mu02 / mass, mu20 / mass);
  }

  /**
   * Returns the radius of gyration of the digit, {@code sqrt(mu20 + mu02)}, a measure of its size.
   *
   * @return spread in pixels
   */
  double spread() {
    return Math.sqrt(mu20 + mu02);
  }

  private static double weight(double value) {
    return Math.max(0.0, value - FLOOR);
  }
}
