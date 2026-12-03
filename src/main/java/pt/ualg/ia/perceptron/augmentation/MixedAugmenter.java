package pt.ualg.ia.perceptron.augmentation;

import java.util.Random;

/**
 * Draws synthetic variants at three intensities so a run sees mild and standard changes as well as
 * the configured intermediate case.
 */
public final class MixedAugmenter implements Augmenter {

  private static final RandomAugmenter MILD = new RandomAugmenter(0.5, 0.5);
  private static final RandomAugmenter STANDARD = RandomAugmenter.standard();
  private static final double MILD_SHARE = 0.25;
  private static final double CONFIGURED_CUTOFF = 0.65;

  private final RandomAugmenter configured;

  /**
   * Builds a mix of 25% mild, 40% configured and 35% standard variants.
   *
   * @param geometry configured geometry intensity
   * @param noise configured noise intensity
   */
  public MixedAugmenter(double geometry, double noise) {
    configured = new RandomAugmenter(geometry, noise);
  }

  @Override
  public double[] augment(double[] image, Random rng) {
    double draw = rng.nextDouble();
    if (draw < MILD_SHARE) {
      return MILD.augment(image, rng);
    }
    if (draw < CONFIGURED_CUTOFF) {
      return configured.augment(image, rng);
    }
    return STANDARD.augment(image, rng);
  }
}
