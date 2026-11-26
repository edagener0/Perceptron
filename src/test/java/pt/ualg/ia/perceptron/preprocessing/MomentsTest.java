package pt.ualg.ia.perceptron.preprocessing;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;
import pt.ualg.ia.perceptron.TestData;
import pt.ualg.ia.perceptron.image.Images;

class MomentsTest {

  @Test
  void computesCentreAndSpreadOfRectangle() {
    Moments m = Moments.of(TestData.rectangle(2, 4, 3, 5));
    assertEquals(3.0, m.row(), 1e-12);
    assertEquals(6.0, m.col(), 1e-12);
    assertEquals(0.0, m.mu11(), 1e-12);
    assertEquals(2.0 / 3.0, m.mu02(), 1e-12);
    assertEquals(2.0, m.mu20(), 1e-12);
    assertEquals(Math.sqrt(2.0 / 3.0 + 2.0), m.spread(), 1e-12);
  }

  @Test
  void ignoresFaintBackground() {
    double[] image = TestData.rectangle(2, 4, 3, 5);
    image[19 * Images.SIDE + 19] = Moments.FLOOR;
    assertEquals(3.0, Moments.of(image).row(), 1e-12);
  }

  @Test
  void emptyImageIsCentred() {
    Moments m = Moments.of(new double[Images.SIZE]);
    assertEquals(Images.CENTER, m.row());
    assertEquals(Images.CENTER, m.col());
    assertEquals(0.0, m.spread());
  }
}
