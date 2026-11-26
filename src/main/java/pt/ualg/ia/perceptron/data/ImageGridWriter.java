package pt.ualg.ia.perceptron.data;

import java.awt.image.BufferedImage;
import java.awt.image.WritableRaster;
import java.io.IOException;
import java.nio.file.Path;
import javax.imageio.ImageIO;
import pt.ualg.ia.perceptron.image.Images;

/** Writes a set of digit images as a single PNG grid, used to illustrate the report. */
public final class ImageGridWriter {

  private static final int GAP = 1;
  private static final int SEPARATOR_GREY = 128;

  private ImageGridWriter() {}

  /**
   * Saves images as a grid in a greyscale PNG file.
   *
   * @param path output file
   * @param images images to save, filled row by row
   * @param columns number of images per grid row
   * @param zoom size of each image pixel on screen
   * @throws IOException if the file cannot be written
   * @throws IllegalArgumentException if there are no images, an image is malformed, or the layout
   *     parameters are not positive
   */
  public static void writePng(Path path, double[][] images, int columns, int zoom)
      throws IOException {
    if (images.length == 0 || columns <= 0 || zoom <= 0) {
      throw new IllegalArgumentException("need at least one image and positive columns and zoom");
    }
    int rows = (images.length + columns - 1) / columns;
    int cell = (Images.SIDE + GAP) * zoom;
    BufferedImage canvas =
        new BufferedImage(columns * cell, rows * cell, BufferedImage.TYPE_BYTE_GRAY);
    WritableRaster raster = canvas.getRaster();
    for (int y = 0; y < canvas.getHeight(); y++) {
      for (int x = 0; x < canvas.getWidth(); x++) {
        raster.setSample(x, y, 0, SEPARATOR_GREY);
      }
    }
    for (int n = 0; n < images.length; n++) {
      Images.check(images[n]);
      int top = n / columns * cell;
      int left = n % columns * cell;
      for (int y = 0; y < Images.SIDE * zoom; y++) {
        for (int x = 0; x < Images.SIDE * zoom; x++) {
          double v = Images.clip(images[n][y / zoom * Images.SIDE + x / zoom]);
          raster.setSample(left + x, top + y, 0, (int) Math.round(v * 255));
        }
      }
    }
    OutputFiles.prepare(path);
    ImageIO.write(canvas, "png", path.toFile());
  }
}
