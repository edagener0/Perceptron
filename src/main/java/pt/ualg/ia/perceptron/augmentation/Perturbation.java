package pt.ualg.ia.perceptron.augmentation;

import java.util.Locale;
import java.util.Random;
import pt.ualg.ia.perceptron.image.Images;

/**
 * Individual perturbations at the standard intensity for controlled robustness measurements.
 * Applied only to copies, so tests can isolate the effect of one kind of variation.
 */
public enum Perturbation implements Augmenter {
  /** Rotation up to 15 degrees in either direction. */
  ROTATION((image, rng) -> Transforms.rotate(image, symmetric(rng, 15))),
  /** Translation up to 1.5 pixels along each axis. */
  SHIFT((image, rng) -> Transforms.translate(image, symmetric(rng, 1.5), symmetric(rng, 1.5))),
  /** Translation up to 1.5 pixels along the horizontal axis only. */
  HORIZONTAL_SHIFT((image, rng) -> Transforms.translate(image, symmetric(rng, 1.5), 0)),
  /** Translation up to 1.5 pixels along the vertical axis only. */
  VERTICAL_SHIFT((image, rng) -> Transforms.translate(image, 0, symmetric(rng, 1.5))),
  /** Gaussian or impulse noise without a geometric transformation. */
  NOISE(
      (image, rng) ->
          rng.nextBoolean()
              ? Transforms.gaussianNoise(image, 0.05 + 0.15 * rng.nextDouble(), rng)
              : Transforms.saltAndPepper(image, 0.02 + 0.06 * rng.nextDouble(), rng)),
  /** Uniform change in scale up to 10% in either direction. */
  SCALE((image, rng) -> Transforms.scale(image, 1 + symmetric(rng, 0.1))),
  /** Thicker or thinner strokes. */
  STROKE(
      (image, rng) ->
          rng.nextBoolean() ? Transforms.thicken(image, 0.5) : Transforms.thin(image, 0.5)),
  /** Smooth local displacement without additional affine changes or noise. */
  ELASTIC(
      (image, rng) ->
          Transforms.elasticDistortion(
              image, 1 + rng.nextDouble(), 2.5 + 1.5 * rng.nextDouble(), rng)),
  /** Combination of transforms and noise used for standard validation. */
  COMBINED(RandomAugmenter.standard());

  private final Augmenter operation;

  Perturbation(Augmenter operation) {
    this.operation = operation;
  }

  /**
   * Returns the stable scenario identifier.
   *
   * @return lower-case identifier used in CSV reports
   */
  public String id() {
    return name().toLowerCase(Locale.ROOT);
  }

  @Override
  public double[] augment(double[] image, Random rng) {
    return Images.clip(operation.augment(image, rng));
  }

  private static double symmetric(Random rng, double maximum) {
    return maximum * (2 * rng.nextDouble() - 1);
  }
}
