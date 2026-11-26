package pt.ualg.ia.perceptron.augmentation;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;
import java.util.Random;
import org.junit.jupiter.api.Test;
import pt.ualg.ia.perceptron.TestData;
import pt.ualg.ia.perceptron.image.Images;

class TransformsTest {

  private static final double[] BAR = TestData.rectangle(5, 9, 10, 2);

  private static double sum(double[] image) {
    return Arrays.stream(image).sum();
  }

  @Test
  void identityTransformationsKeepTheImage() {
    assertArrayEquals(BAR, Transforms.rotate(BAR, 0), 1e-12);
    assertArrayEquals(BAR, Transforms.translate(BAR, 0, 0), 1e-12);
    assertArrayEquals(BAR, Transforms.scale(BAR, 1), 1e-12);
  }

  @Test
  void translateMovesPixels() {
    double[] moved = Transforms.translate(BAR, 2, 1);
    assertEquals(1.0, moved[6 * Images.SIDE + 11], 1e-12);
    assertEquals(0.0, moved[5 * Images.SIDE + 9], 1e-12);
  }

  @Test
  void rotatingVerticalBarByNinetyDegreesMakesItHorizontal() {
    double[] rotated = Transforms.rotate(TestData.rectangle(4, 9, 12, 2), 90);
    double row = 0;
    double column = 0;
    for (int r = 0; r < Images.SIDE; r++) {
      for (int c = 0; c < Images.SIDE; c++) {
        row += rotated[r * Images.SIDE + c] * Math.abs(r - Images.CENTER);
        column += rotated[r * Images.SIDE + c] * Math.abs(c - Images.CENTER);
      }
    }
    assertTrue(column > row);
  }

  @Test
  void scalingChangesTheInk() {
    assertTrue(sum(Transforms.scale(BAR, 1.3)) > sum(BAR));
    assertTrue(sum(Transforms.scale(BAR, 0.7)) < sum(BAR));
  }

  @Test
  void affineRejectsInvalidScale() {
    assertThrows(IllegalArgumentException.class, () -> Transforms.affine(BAR, 0, 0, 0, 0, 0));
    assertThrows(
        IllegalArgumentException.class, () -> Transforms.affine(BAR, 0, Double.NaN, 0, 0, 0));
    assertThrows(
        IllegalArgumentException.class, () -> Transforms.affine(new double[2], 0, 1, 0, 0, 0));
  }

  @Test
  void elasticDistortionIsReproducibleAndChangesTheImage() {
    double[] a = Transforms.elasticDistortion(BAR, 2, 3, new Random(1));
    double[] b = Transforms.elasticDistortion(BAR, 2, 3, new Random(1));
    assertArrayEquals(a, b);
    assertNotEquals(Arrays.toString(BAR), Arrays.toString(a));
  }

  @Test
  void gaussianNoiseStaysInUnitInterval() {
    double[] noisy = Transforms.gaussianNoise(BAR, 0.5, new Random(2));
    for (double v : noisy) {
      assertTrue(v >= 0 && v <= 1);
    }
    assertNotEquals(sum(BAR), sum(noisy));
  }

  @Test
  void saltAndPepperReplacesTheRequestedFraction() {
    assertArrayEquals(BAR, Transforms.saltAndPepper(BAR, 0, new Random(3)));
    double[] all = Transforms.saltAndPepper(BAR, 1, new Random(3));
    assertNotEquals(sum(BAR), sum(all));
  }

  @Test
  void thickenAndThinChangeTheStroke() {
    assertTrue(sum(Transforms.thicken(BAR, 1)) > sum(BAR));
    assertTrue(sum(Transforms.thin(BAR, 1)) < sum(BAR));
    assertArrayEquals(BAR, Transforms.thin(BAR, 0), 1e-12);
  }

  @Test
  void gaussianBlurPreservesConstantImage() {
    double[] grey = new double[Images.SIZE];
    Arrays.fill(grey, 0.4);
    double[] blurred = Transforms.gaussianBlur(grey, 1.0);
    for (double v : blurred) {
      assertEquals(0.4, v, 1e-12);
    }
  }
}
