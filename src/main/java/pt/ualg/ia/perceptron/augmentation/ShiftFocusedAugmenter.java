package pt.ualg.ia.perceptron.augmentation;

import java.util.Random;

/** Generates additional shifted training images while retaining a mix of other perturbations. */
public final class ShiftFocusedAugmenter implements Augmenter {

  private static final double SHIFT_SHARE = 0.60;
  private final Augmenter mixed;

  /**
   * Builds a profile that uses translations on both axes for 60% of the generated examples.
   *
   * @param geometry configured geometry intensity for the mixed variants
   * @param noise configured noise intensity for the mixed variants
   */
  public ShiftFocusedAugmenter(double geometry, double noise) {
    mixed = new MixedAugmenter(geometry, noise);
  }

  @Override
  public double[] augment(double[] image, Random rng) {
    return rng.nextDouble() < SHIFT_SHARE
        ? Perturbation.SHIFT.augment(image, rng)
        : mixed.augment(image, rng);
  }
}
