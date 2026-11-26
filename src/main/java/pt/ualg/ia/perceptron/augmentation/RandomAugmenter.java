package pt.ualg.ia.perceptron.augmentation;

import java.util.Random;
import pt.ualg.ia.perceptron.image.Images;

/**
 * Random combination of geometric distortions, stroke changes and noise.
 *
 * <p>With both intensities equal to 1 the ranges are the defaults suggested with the problem
 * statement:
 *
 * <ul>
 *   <li>affine: rotation in [-15, 15] degrees, scale in [0.9, 1.1], shear in [-0.15, 0.15], shift
 *       in [-1.5, 1.5] pixels;
 *   <li>elastic distortion with probability 0.5 (alpha in [1, 2], sigma in [2.5, 4]);
 *   <li>thicker strokes with probability 0.15, thinner with probability 0.15;
 *   <li>Gaussian noise (sigma in [0.05, 0.2]) with probability 0.3, or salt-and-pepper noise (2% to
 *       8% of the pixels) with probability 0.2.
 * </ul>
 *
 * <p>{@code geometry} multiplies the amplitude of the rotation, scaling, shear, shift and elastic
 * displacement; {@code noise} multiplies the amplitude of both kinds of noise.
 *
 * @param geometry intensity of the geometric transformations, at least 0
 * @param noise intensity of the noise, at least 0
 */
public record RandomAugmenter(double geometry, double noise) implements Augmenter {

  private static final double MAX_ROTATION = 15;
  private static final double MAX_SCALE_CHANGE = 0.1;
  private static final double MAX_SHEAR = 0.15;
  private static final double MAX_SHIFT = 1.5;
  private static final double ELASTIC_PROBABILITY = 0.5;
  private static final double THICKEN_PROBABILITY = 0.15;
  private static final double THIN_PROBABILITY = 0.15;
  private static final double MORPH_STRENGTH = 0.5;
  private static final double GAUSSIAN_PROBABILITY = 0.3;
  private static final double SALT_PEPPER_PROBABILITY = 0.2;

  /**
   * Creates an augmenter after validating the intensities.
   *
   * @throws IllegalArgumentException if an intensity is negative or not finite
   */
  public RandomAugmenter {
    if (!(geometry >= 0 && noise >= 0 && Double.isFinite(geometry) && Double.isFinite(noise))) {
      throw new IllegalArgumentException("intensities must be finite and >= 0");
    }
  }

  /**
   * Returns the augmenter with the ranges suggested with the problem statement.
   *
   * @return augmenter with both intensities equal to 1
   */
  public static RandomAugmenter standard() {
    return new RandomAugmenter(1, 1);
  }

  @Override
  public double[] augment(double[] image, Random rng) {
    double g = geometry;
    double[] out =
        Transforms.affine(
            image,
            uniform(rng, -MAX_ROTATION * g, MAX_ROTATION * g),
            uniform(rng, 1 - MAX_SCALE_CHANGE * g, 1 + MAX_SCALE_CHANGE * g),
            uniform(rng, -MAX_SHEAR * g, MAX_SHEAR * g),
            uniform(rng, -MAX_SHIFT * g, MAX_SHIFT * g),
            uniform(rng, -MAX_SHIFT * g, MAX_SHIFT * g));
    if (rng.nextDouble() < ELASTIC_PROBABILITY) {
      out = Transforms.elasticDistortion(out, g * uniform(rng, 1, 2), uniform(rng, 2.5, 4), rng);
    }
    double p = rng.nextDouble();
    if (p < THICKEN_PROBABILITY) {
      out = Transforms.thicken(out, MORPH_STRENGTH);
    } else if (p < THICKEN_PROBABILITY + THIN_PROBABILITY) {
      out = Transforms.thin(out, MORPH_STRENGTH);
    }
    p = rng.nextDouble();
    if (p < GAUSSIAN_PROBABILITY) {
      out = Transforms.gaussianNoise(out, noise * uniform(rng, 0.05, 0.2), rng);
    } else if (p < GAUSSIAN_PROBABILITY + SALT_PEPPER_PROBABILITY) {
      out = Transforms.saltAndPepper(out, noise * uniform(rng, 0.02, 0.08), rng);
    }
    return Images.clip(out);
  }

  private static double uniform(Random rng, double lo, double hi) {
    return lo + (hi - lo) * rng.nextDouble();
  }
}
