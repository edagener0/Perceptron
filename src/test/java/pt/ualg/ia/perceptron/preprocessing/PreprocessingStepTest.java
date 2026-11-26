package pt.ualg.ia.perceptron.preprocessing;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;
import org.junit.jupiter.api.Test;
import pt.ualg.ia.perceptron.TestData;
import pt.ualg.ia.perceptron.augmentation.Transforms;
import pt.ualg.ia.perceptron.image.Images;

class PreprocessingStepTest {

  private static final double[] EMPTY = new double[Images.SIZE];

  @Test
  void medianRemovesIsolatedPixels() {
    double[] image = TestData.rectangle(4, 4, 8, 8);
    image[0] = 1.0;
    double[] out = PreprocessingStep.MEDIAN.apply(image);
    assertEquals(0.0, out[0]);
    assertEquals(1.0, out[8 * Images.SIDE + 8]);
  }

  @Test
  void despeckleRemovesOnlyPixelsThatDisagreeWithTheirNeighbours() {
    double[] image = TestData.rectangle(4, 8, 12, 3);
    image[0] = 1.0;
    image[2 * Images.SIDE + 2] = 0.4;
    double[] out = PreprocessingStep.DESPECKLE.apply(image);
    assertEquals(0.0, out[0]);
    assertEquals(0.4, out[2 * Images.SIDE + 2]);
    for (int r = 5; r < 15; r++) {
      for (int c = 8; c < 11; c++) {
        assertEquals(1.0, out[r * Images.SIDE + c], "stroke pixel " + r + "," + c);
      }
    }
  }

  @Test
  void centerMovesTheCentreOfMassToTheMiddle() {
    double[] out = PreprocessingStep.CENTER.apply(TestData.rectangle(0, 0, 4, 4));
    Moments m = Moments.of(out);
    assertEquals(Images.CENTER, m.row(), 1e-9);
    assertEquals(Images.CENTER, m.col(), 1e-9);
  }

  @Test
  void deskewStraightensShearedBar() {
    double[] sheared = Transforms.affine(TestData.rectangle(3, 9, 14, 2), 0, 1, 0.4, 0, 0);
    assertTrue(Math.abs(Moments.of(sheared).mu11()) > 0.5);
    double[] out = PreprocessingStep.DESKEW.apply(sheared);
    assertEquals(0.0, Moments.of(out).mu11(), 0.2);
  }

  @Test
  void normalizeRescalesToTheReferenceSpread() {
    double[] small = PreprocessingStep.NORMALIZE.apply(TestData.rectangle(7, 7, 6, 6));
    double[] large = PreprocessingStep.NORMALIZE.apply(TestData.rectangle(3, 3, 14, 14));
    assertEquals(Moments.of(small).spread(), Moments.of(large).spread(), 0.6);
  }

  @Test
  void geometricStepsLeaveAnEmptyImageEmpty() {
    for (PreprocessingStep step : PreprocessingStep.values()) {
      assertArrayEquals(EMPTY, step.apply(EMPTY), 1e-12, step.id());
    }
  }

  @Test
  void blurSpreadsInk() {
    double[] image = TestData.rectangle(10, 10, 1, 1);
    double[] out = PreprocessingStep.BLUR.apply(image);
    assertTrue(out[10 * Images.SIDE + 11] > 0);
    assertEquals(1.0, Arrays.stream(out).sum(), 1e-9);
  }

  @Test
  void identifiersRoundTrip() {
    for (PreprocessingStep step : PreprocessingStep.values()) {
      assertEquals(step, PreprocessingStep.fromId(" " + step.id().toUpperCase() + " "));
    }
    assertThrows(IllegalArgumentException.class, () -> PreprocessingStep.fromId("rotate"));
  }
}
