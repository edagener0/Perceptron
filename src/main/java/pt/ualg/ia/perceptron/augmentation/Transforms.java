package pt.ualg.ia.perceptron.augmentation;

import java.util.Random;
import pt.ualg.ia.perceptron.image.Images;

/**
 * Deterministic and random image transformations used for data augmentation, adapted from the
 * utilities distributed with the problem statement.
 *
 * <p>Every method returns a new image and never modifies its input. Random methods take a {@link
 * Random}, so experiments are reproducible with a fixed seed.
 */
public final class Transforms {

  private static final int MORPH_RADIUS = 1;

  private Transforms() {}

  /**
   * Rotates an image around its centre.
   *
   * @param image image
   * @param degrees rotation angle; positive values rotate counter-clockwise
   * @return rotated image
   */
  public static double[] rotate(double[] image, double degrees) {
    return affine(image, degrees, 1.0, 0.0, 0.0, 0.0);
  }

  /**
   * Shifts an image.
   *
   * @param image image
   * @param dx horizontal shift in pixels (positive = right)
   * @param dy vertical shift in pixels (positive = down)
   * @return shifted image
   */
  public static double[] translate(double[] image, double dx, double dy) {
    return affine(image, 0.0, 1.0, 0.0, dx, dy);
  }

  /**
   * Scales an image around its centre.
   *
   * @param image image
   * @param factor scale factor (0.9 = 10% smaller, 1.1 = 10% larger)
   * @return scaled image
   */
  public static double[] scale(double[] image, double factor) {
    return affine(image, 0.0, factor, 0.0, 0.0, 0.0);
  }

  /**
   * General affine transformation around the image centre: shear, then scale, then rotate, then
   * translate, with bilinear interpolation.
   *
   * @param image image
   * @param degrees rotation angle (positive = counter-clockwise)
   * @param factor scale factor (1 = no scaling)
   * @param shear horizontal shear (0 = none)
   * @param dx horizontal shift in pixels (positive = right)
   * @param dy vertical shift in pixels (positive = down)
   * @return transformed image; pixels coming from outside the source are 0
   * @throws IllegalArgumentException if the image is malformed or the factor is not positive
   */
  public static double[] affine(
      double[] image, double degrees, double factor, double shear, double dx, double dy) {
    Images.check(image);
    if (factor <= 0 || Double.isNaN(factor)) {
      throw new IllegalArgumentException("scale factor must be positive: " + factor);
    }
    // Forward map p' = F p + d with F = R * S * H, in screen coordinates (y points down).
    double a = Math.toRadians(degrees);
    double cos = Math.cos(a);
    double sin = Math.sin(a);
    double f00 = factor * cos;
    double f01 = factor * (cos * shear + sin);
    double f10 = -factor * sin;
    double f11 = factor * (-sin * shear + cos);
    double det = f00 * f11 - f01 * f10;
    double i00 = f11 / det;
    double i01 = -f01 / det;
    double i10 = -f10 / det;
    double i11 = f00 / det;
    double[] out = new double[Images.SIZE];
    for (int r = 0; r < Images.SIDE; r++) {
      for (int c = 0; c < Images.SIDE; c++) {
        double x = c - Images.CENTER - dx;
        double y = r - Images.CENTER - dy;
        double sourceCol = i00 * x + i01 * y + Images.CENTER;
        double sourceRow = i10 * x + i11 * y + Images.CENTER;
        out[r * Images.SIDE + c] = Images.bilinear(image, sourceRow, sourceCol);
      }
    }
    return out;
  }

  /**
   * Elastic distortion (Simard et al., 2003): every pixel is displaced by a smooth random field.
   *
   * @param image image
   * @param alpha maximum displacement in pixels
   * @param sigma smoothness of the displacement field, in pixels
   * @param rng random number generator
   * @return distorted image
   */
  public static double[] elasticDistortion(double[] image, double alpha, double sigma, Random rng) {
    Images.check(image);
    double[] kernel = gaussianKernel(sigma);
    double[] fx = randomField(kernel, rng);
    double[] fy = randomField(kernel, rng);
    double[] out = new double[Images.SIZE];
    for (int r = 0; r < Images.SIDE; r++) {
      for (int c = 0; c < Images.SIDE; c++) {
        int k = r * Images.SIDE + c;
        out[k] = Images.bilinear(image, r + alpha * fy[k], c + alpha * fx[k]);
      }
    }
    return out;
  }

  /**
   * Adds Gaussian noise to every pixel and clips the result to [0, 1].
   *
   * @param image image
   * @param sigma standard deviation of the noise
   * @param rng random number generator
   * @return noisy image
   */
  public static double[] gaussianNoise(double[] image, double sigma, Random rng) {
    Images.check(image);
    double[] out = new double[Images.SIZE];
    for (int k = 0; k < Images.SIZE; k++) {
      out[k] = Images.clip(image[k] + sigma * rng.nextGaussian());
    }
    return out;
  }

  /**
   * Replaces each pixel, with the given probability, by a uniformly random grey level.
   *
   * @param image image
   * @param probability fraction of pixels to replace
   * @param rng random number generator
   * @return noisy image
   */
  public static double[] saltAndPepper(double[] image, double probability, Random rng) {
    Images.check(image);
    double[] out = image.clone();
    for (int k = 0; k < Images.SIZE; k++) {
      if (rng.nextDouble() < probability) {
        out[k] = rng.nextDouble();
      }
    }
    return out;
  }

  /**
   * Thickens the strokes by blending each pixel with the maximum of its 3x3 neighbourhood.
   *
   * @param image image
   * @param strength 0 = no change, 1 = full grey-level dilation
   * @return image with thicker strokes
   */
  public static double[] thicken(double[] image, double strength) {
    return morph(image, strength, true);
  }

  /**
   * Thins the strokes by blending each pixel with the minimum of its 3x3 neighbourhood.
   *
   * @param image image
   * @param strength 0 = no change, 1 = full grey-level erosion
   * @return image with thinner strokes
   */
  public static double[] thin(double[] image, double strength) {
    return morph(image, strength, false);
  }

  /**
   * Separable Gaussian blur; borders repeat the edge values.
   *
   * @param image image
   * @param sigma standard deviation of the kernel, in pixels
   * @return blurred image
   */
  public static double[] gaussianBlur(double[] image, double sigma) {
    Images.check(image);
    return blurWithKernel(image, gaussianKernel(sigma));
  }

  private static double[] gaussianKernel(double sigma) {
    int radius = Math.max(1, (int) Math.ceil(3 * sigma));
    double[] kernel = new double[2 * radius + 1];
    double sum = 0;
    for (int i = -radius; i <= radius; i++) {
      kernel[i + radius] = Math.exp(-i * i / (2 * sigma * sigma));
      sum += kernel[i + radius];
    }
    for (int i = 0; i < kernel.length; i++) {
      kernel[i] /= sum;
    }
    return kernel;
  }

  private static double[] blurWithKernel(double[] image, double[] kernel) {
    int radius = kernel.length / 2;
    double[] tmp = new double[Images.SIZE];
    double[] out = new double[Images.SIZE];
    for (int r = 0; r < Images.SIDE; r++) {
      int row = r * Images.SIDE;
      for (int c = 0; c < Images.SIDE; c++) {
        double s = 0;
        for (int i = -radius; i <= radius; i++) {
          s += kernel[i + radius] * image[row + clampIndex(c + i)];
        }
        tmp[row + c] = s;
      }
    }
    for (int r = 0; r < Images.SIDE; r++) {
      int row = r * Images.SIDE;
      for (int i = -radius; i <= radius; i++) {
        int source = clampIndex(r + i) * Images.SIDE;
        double weight = kernel[i + radius];
        for (int c = 0; c < Images.SIDE; c++) {
          out[row + c] += weight * tmp[source + c];
        }
      }
    }
    return out;
  }

  private static int clampIndex(int i) {
    return Math.min(Images.SIDE - 1, Math.max(0, i));
  }

  /** Smooth random field with values in [-1, 1]: uniform noise, Gaussian blur, rescaling. */
  private static double[] randomField(double[] kernel, Random rng) {
    double[] f = new double[Images.SIZE];
    for (int k = 0; k < Images.SIZE; k++) {
      f[k] = 2 * rng.nextDouble() - 1;
    }
    f = blurWithKernel(f, kernel);
    double max = 1e-12;
    for (double v : f) {
      max = Math.max(max, Math.abs(v));
    }
    for (int k = 0; k < Images.SIZE; k++) {
      f[k] /= max;
    }
    return f;
  }

  private static double[] morph(double[] image, double strength, boolean dilate) {
    Images.check(image);
    double[] out = new double[Images.SIZE];
    for (int r = 0; r < Images.SIDE; r++) {
      for (int c = 0; c < Images.SIDE; c++) {
        double v = image[r * Images.SIDE + c];
        double m = v;
        for (int i = -MORPH_RADIUS; i <= MORPH_RADIUS; i++) {
          for (int j = -MORPH_RADIUS; j <= MORPH_RADIUS; j++) {
            double p = Images.pixel(image, r + i, c + j);
            m = dilate ? Math.max(m, p) : Math.min(m, p);
          }
        }
        out[r * Images.SIDE + c] = (1 - strength) * v + strength * m;
      }
    }
    return out;
  }
}
