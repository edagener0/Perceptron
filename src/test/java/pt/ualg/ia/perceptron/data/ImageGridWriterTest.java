package pt.ualg.ia.perceptron.data;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;
import javax.imageio.ImageIO;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import pt.ualg.ia.perceptron.TestData;

class ImageGridWriterTest {

  @TempDir Path dir;

  @Test
  void writesGridWithSeparators() throws IOException {
    Path out = dir.resolve("figs/grid.png");
    double[][] images = {TestData.rectangle(0, 0, 20, 20), new double[400], new double[400]};
    ImageGridWriter.writePng(out, images, 2, 2);
    BufferedImage png = ImageIO.read(out.toFile());
    assertEquals(84, png.getWidth());
    assertEquals(84, png.getHeight());
    assertEquals(255, png.getRaster().getSample(0, 0, 0));
    assertEquals(0, png.getRaster().getSample(42, 0, 0));
    assertEquals(128, png.getRaster().getSample(41, 0, 0));
  }

  @Test
  void rejectsInvalidLayouts() {
    Path out = dir.resolve("x.png");
    double[][] one = {new double[400]};
    assertThrows(
        IllegalArgumentException.class, () -> ImageGridWriter.writePng(out, new double[0][], 1, 1));
    assertThrows(IllegalArgumentException.class, () -> ImageGridWriter.writePng(out, one, 0, 1));
    assertThrows(IllegalArgumentException.class, () -> ImageGridWriter.writePng(out, one, 1, 0));
  }
}
