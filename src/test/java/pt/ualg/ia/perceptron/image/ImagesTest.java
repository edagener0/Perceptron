package pt.ualg.ia.perceptron.image;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;
import pt.ualg.ia.perceptron.TestData;

class ImagesTest {

  @Test
  void checkRejectsNullAndWrongSize() {
    assertThrows(IllegalArgumentException.class, () -> Images.check(null));
    assertThrows(IllegalArgumentException.class, () -> Images.check(new double[3]));
    Images.check(new double[Images.SIZE]);
  }

  @Test
  void pixelReturnsZeroOutsideTheImage() {
    double[] image = TestData.rectangle(0, 0, 20, 20);
    assertEquals(0.0, Images.pixel(image, -1, 5));
    assertEquals(0.0, Images.pixel(image, 20, 5));
    assertEquals(0.0, Images.pixel(image, 5, -1));
    assertEquals(0.0, Images.pixel(image, 5, 20));
    assertEquals(1.0, Images.pixel(image, 5, 5));
  }

  @Test
  void bilinearInterpolatesBetweenPixels() {
    double[] image = new double[Images.SIZE];
    image[0] = 1.0;
    assertEquals(1.0, Images.bilinear(image, 0, 0), 1e-12);
    assertEquals(0.5, Images.bilinear(image, 0, 0.5), 1e-12);
    assertEquals(0.25, Images.bilinear(image, 0.5, 0.5), 1e-12);
  }

  @Test
  void clipLimitsValuesToUnitInterval() {
    assertEquals(0.0, Images.clip(-0.2));
    assertEquals(1.0, Images.clip(1.7));
    assertEquals(0.3, Images.clip(0.3));
    assertArrayEquals(new double[] {0, 0.5, 1}, Images.clip(new double[] {-1, 0.5, 2}));
    double[][] clipped = Images.clip(new double[][] {{-1}, {2}});
    assertEquals(0.0, clipped[0][0]);
    assertEquals(1.0, clipped[1][0]);
  }

  @Test
  void toAsciiDrawsBrightPixelsAsHashes() {
    String ascii = Images.toAscii(TestData.rectangle(0, 0, 1, 20));
    String[] lines = ascii.split("\n");
    assertEquals(20, lines.length);
    assertEquals("#".repeat(20), lines[0]);
    assertEquals(" ".repeat(20), lines[1]);
  }
}
