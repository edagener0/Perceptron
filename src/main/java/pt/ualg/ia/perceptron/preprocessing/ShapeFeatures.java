package pt.ualg.ia.perceptron.preprocessing;

import java.util.Arrays;
import pt.ualg.ia.perceptron.augmentation.Transforms;
import pt.ualg.ia.perceptron.image.Images;

/** Measures contours, enclosed background and local gradients in the original pixel grid. */
final class ShapeFeatures {

  private static final double[] LEVELS = {0.25, 0.45, 0.65};
  private static final int SIDE = Images.SIDE;
  private static final int PAD = SIDE + 2;
  private static final int BANDS = 3;
  private static final int CONTOUR_SIZE = 4;
  private static final int HOLE_SIZE = 4;
  private static final int BINS = 8;
  private static final int CELLS = 4;
  private static final double[] CELL_POSITIONS = cellPositions();
  private static final int SHAPE_SIZE = BANDS * CONTOUR_SIZE + 2 + 2 * HOLE_SIZE;
  private static final int GRADIENT_START = LEVELS.length * SHAPE_SIZE;
  private static final int LOCAL_START = GRADIENT_START + BINS;
  private static final int SIZE = LOCAL_START + CELLS * CELLS * (BINS + 1);
  private static final double EPSILON = 1e-9;

  private ShapeFeatures() {}

  /**
   * Extracts a fixed-length vector from the image grid.
   *
   * @param image image with pixel values in [0, 1]
   * @return shape features in [0, 1]
   */
  static double[] extract(double[] image) {
    double[] features = new double[SIZE];
    double[] gray = Transforms.gaussianBlur(image, 0.6);
    int[] mask = new int[PAD * PAD];
    int[] queue = new int[mask.length];
    for (int i = 0; i < LEVELS.length; i++) {
      describeMask(gray, LEVELS[i], mask, queue, features, i * SHAPE_SIZE);
    }
    describeGradients(gray, features);
    for (int i = 0; i < features.length; i++) {
      features[i] = Images.clip(features[i]);
    }
    return features;
  }

  private static void describeMask(
      double[] gray, double level, int[] mask, int[] queue, double[] out, int start) {
    Arrays.fill(mask, 0);
    int[] left = new int[SIDE];
    int[] right = new int[SIDE];
    int[] rowInk = new int[SIDE];
    int firstRow = SIDE;
    int lastRow = -1;
    int firstCol = SIDE;
    int lastCol = -1;
    int ink = 0;
    for (int row = 0; row < SIDE; row++) {
      for (int col = 0; col < SIDE; col++) {
        if (gray[row * SIDE + col] >= level) {
          mask[(row + 1) * PAD + col + 1] = -1;
          if (rowInk[row] == 0) {
            left[row] = col;
            firstRow = Math.min(firstRow, row);
          }
          right[row] = col;
          rowInk[row]++;
          lastRow = row;
          firstCol = Math.min(firstCol, col);
          lastCol = Math.max(lastCol, col);
          ink++;
        }
      }
    }
    int height = Math.max(1, lastRow - firstRow + 1);
    int width = Math.max(1, lastCol - firstCol + 1);
    int area = height * width;
    int[] rowsPerBand = new int[BANDS];
    for (int row = 0; row < SIDE; row++) {
      int band = BANDS * row / SIDE;
      if (rowInk[row] > 0) {
        rowsPerBand[band]++;
        int offset = start + band * CONTOUR_SIZE;
        out[offset] += left[row];
        out[offset + 1] += SIDE - 1 - right[row];
        out[offset + 2] += right[row] - left[row] + 1 - rowInk[row];
        out[offset + 3] += rowInk[row];
      }
    }
    for (int i = 0; i < BANDS * CONTOUR_SIZE; i++) {
      out[start + i] /= SIDE * Math.max(1, rowsPerBand[i / CONTOUR_SIZE]);
    }
    int end = start + BANDS * CONTOUR_SIZE;
    out[end] = (double) ink / area;
    out[end + 1] = (double) width / (height + width);
    describeHoles(mask, queue, area, out, end + 2);
    bridgeGaps(mask);
    describeHoles(mask, queue, area, out, end + 2 + HOLE_SIZE);
  }

  private static void bridgeGaps(int[] mask) {
    // Measure holes again after bridging single-pixel gaps between opposing stroke pixels.
    for (int row = 1; row <= SIDE; row++) {
      for (int col = 1; col <= SIDE; col++) {
        int i = row * PAD + col;
        if (mask[i] != -1
            && ((mask[i - 1] == -1 && mask[i + 1] == -1)
                || (mask[i - PAD] == -1 && mask[i + PAD] == -1)
                || (mask[i - PAD - 1] == -1 && mask[i + PAD + 1] == -1)
                || (mask[i - PAD + 1] == -1 && mask[i + PAD - 1] == -1))) {
          mask[i] = -2;
        }
      }
    }
    for (int i = 0; i < mask.length; i++) {
      mask[i] = mask[i] < 0 ? -1 : 0;
    }
  }

  private static void describeHoles(int[] mask, int[] queue, int area, double[] out, int start) {
    flood(mask, queue, 0);
    int count = 0;
    int total = 0;
    int largest = 0;
    int second = 0;
    for (int i = 0; i < mask.length; i++) {
      if (mask[i] == 0) {
        int size = flood(mask, queue, i);
        if (size >= 2) {
          count++;
          total += size;
          second = Math.max(second, Math.min(largest, size));
          largest = Math.max(largest, size);
        }
      }
    }
    out[start] = Math.min(3, count) / 3.0;
    out[start + 1] = (double) total / area;
    out[start + 2] = (double) largest / area;
    out[start + 3] = (double) second / area;
  }

  private static int flood(int[] mask, int[] queue, int start) {
    int tail = 1;
    mask[start] = 1;
    queue[0] = start;
    for (int head = 0; head < tail; head++) {
      int i = queue[head];
      if (i >= PAD) {
        tail = enqueue(mask, queue, tail, i - PAD);
      }
      if (i < mask.length - PAD) {
        tail = enqueue(mask, queue, tail, i + PAD);
      }
      if (i % PAD != 0) {
        tail = enqueue(mask, queue, tail, i - 1);
      }
      if (i % PAD != PAD - 1) {
        tail = enqueue(mask, queue, tail, i + 1);
      }
    }
    return tail;
  }

  private static int enqueue(int[] mask, int[] queue, int tail, int i) {
    if (mask[i] == 0) {
      mask[i] = 1;
      queue[tail] = i;
      return tail + 1;
    }
    return tail;
  }

  private static void describeGradients(double[] gray, double[] out) {
    double gradientMass = EPSILON;
    double inkMass = EPSILON;
    for (int row = 0; row < SIDE; row++) {
      for (int col = 0; col < SIDE; col++) {
        double dx = Images.pixel(gray, row, col + 1) - Images.pixel(gray, row, col - 1);
        double dy = Images.pixel(gray, row + 1, col) - Images.pixel(gray, row - 1, col);
        double magnitude = Math.sqrt(dx * dx + dy * dy);
        double angle = (Math.atan2(dy, dx) + Math.PI) * (BINS / (2 * Math.PI));
        int bin = (int) angle;
        double high = (angle - bin) * magnitude;
        double ink = Math.max(0, gray[row * SIDE + col] - 0.15);
        if (row > 0 && row < SIDE - 1 && col > 0 && col < SIDE - 1) {
          out[GRADIENT_START + bin % BINS] += magnitude - high;
          out[GRADIENT_START + (bin + 1) % BINS] += high;
          gradientMass += magnitude;
        }
        addLocal(out, CELL_POSITIONS[row], CELL_POSITIONS[col], bin, magnitude - high, high, ink);
        inkMass += ink;
      }
    }
    for (int i = GRADIENT_START; i < LOCAL_START; i++) {
      out[i] /= gradientMass;
    }
    for (int i = LOCAL_START; i < out.length; i += BINS + 1) {
      for (int bin = 0; bin < BINS; bin++) {
        out[i + bin] *= 12 / gradientMass;
      }
      out[i + BINS] *= 8 / inkMass;
    }
  }

  private static double[] cellPositions() {
    // Histogram cells are anchored to the image grid with the same weights for every image.
    double[] cells = new double[SIDE];
    for (int i = 0; i < SIDE; i++) {
      double cell = (i + 0.5) * CELLS / SIDE - 0.5;
      cells[i] = Math.max(0, Math.min(CELLS - 1, cell));
    }
    return cells;
  }

  private static void addLocal(
      double[] out, double row, double col, int bin, double low, double high, double ink) {
    int firstRow = (int) row;
    int firstCol = (int) col;
    for (int r = firstRow; r <= Math.min(firstRow + 1, CELLS - 1); r++) {
      for (int c = firstCol; c <= Math.min(firstCol + 1, CELLS - 1); c++) {
        double weight = (1 - Math.abs(row - r)) * (1 - Math.abs(col - c));
        int offset = LOCAL_START + (r * CELLS + c) * (BINS + 1);
        out[offset + bin % BINS] += weight * low;
        out[offset + (bin + 1) % BINS] += weight * high;
        out[offset + BINS] += weight * ink;
      }
    }
  }
}
