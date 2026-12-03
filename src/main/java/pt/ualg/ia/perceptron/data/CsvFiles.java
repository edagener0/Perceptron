package pt.ualg.ia.perceptron.data;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import pt.ualg.ia.perceptron.image.Images;

/**
 * Reads the CSV files of the problem ({@code dataset.csv}, {@code labels.csv}, {@code evalX.csv})
 * and writes the Kaggle submission.
 */
public final class CsvFiles {

  /** Digit encoded as target 0. */
  public static final int DIGIT_ZERO = 3;

  /** Digit encoded as target 1. */
  public static final int DIGIT_ONE = 8;

  private static final char BYTE_ORDER_MARK = '﻿';

  private CsvFiles() {}

  /**
   * Reads a numeric CSV file into a matrix, one row per non-empty line.
   *
   * <p>A leading UTF-8 byte order mark is ignored, and so is a first line that is not numeric (a
   * header such as {@code id,label}).
   *
   * @param path CSV file
   * @return matrix with one row per line
   * @throws IOException if the file cannot be read
   * @throws IllegalArgumentException if a value is not a number or the rows have different lengths
   */
  public static double[][] readMatrix(Path path) throws IOException {
    List<double[]> rows = new ArrayList<>();
    int lineNumber = 0;
    int columns = -1;
    try (BufferedReader in = Files.newBufferedReader(path, StandardCharsets.UTF_8)) {
      String line = in.readLine();
      while (line != null) {
        lineNumber++;
        line = stripByteOrderMark(line).trim();
        String[] parts = line.split(",", -1);
        boolean header = rows.isEmpty() && !isNumeric(parts[0].trim());
        if (!line.isEmpty() && !header) {
          if (columns < 0) {
            columns = parts.length;
          } else if (parts.length != columns) {
            throw new IllegalArgumentException(
                path + ", line " + lineNumber + ": expected " + columns + " columns");
          }
          rows.add(parseRow(path, lineNumber, parts));
        }
        line = in.readLine();
      }
    }
    return rows.toArray(new double[0][]);
  }

  /**
   * Reads a label file with one integer label per line; with several columns the last one is used.
   *
   * @param path label file
   * @return labels in file order
   * @throws IOException if the file cannot be read
   * @throws IllegalArgumentException if a label is not an integer
   */
  public static int[] readLabels(Path path) throws IOException {
    double[][] m = readMatrix(path);
    int[] labels = new int[m.length];
    for (int i = 0; i < m.length; i++) {
      double v = m[i][m[i].length - 1];
      if (Math.abs(v - Math.rint(v)) > 0 || v < Integer.MIN_VALUE || v > Integer.MAX_VALUE) {
        throw new IllegalArgumentException(path + ", row " + (i + 1) + ": not an integer: " + v);
      }
      labels[i] = (int) v;
    }
    return labels;
  }

  /**
   * Converts digit labels into perceptron targets: 3 becomes 0 and 8 becomes 1.
   *
   * @param digits labels as read from {@code labels.csv}
   * @return targets in {0, 1}
   * @throws IllegalArgumentException if a label is neither 3 nor 8
   */
  public static double[] encodeLabels(int[] digits) {
    double[] t = new double[digits.length];
    for (int i = 0; i < digits.length; i++) {
      if (digits[i] == DIGIT_ONE) {
        t[i] = 1.0;
      } else if (digits[i] != DIGIT_ZERO) {
        throw new IllegalArgumentException("row " + (i + 1) + ": unexpected label " + digits[i]);
      }
    }
    return t;
  }

  /**
   * Reads the finite pixel values of 20-by-20 images without modifying them.
   *
   * @param path CSV file
   * @return one 400-pixel vector per image
   * @throws IOException if the file cannot be read
   * @throws IllegalArgumentException if it contains no images or an image has the wrong width
   */
  public static double[][] readImages(Path path) throws IOException {
    double[][] images = readMatrix(path);
    if (images.length == 0) {
      throw new IllegalArgumentException(path + ": no images");
    }
    if (images[0].length != Images.SIZE) {
      throw new IllegalArgumentException(path + ": expected " + Images.SIZE + " pixels per image");
    }
    return images;
  }

  /**
   * Loads the labelled dataset with the pixel values exactly as stored in the CSV.
   *
   * @param inputs path of {@code dataset.csv}
   * @param labels path of {@code labels.csv}
   * @return dataset with targets 0 (digit 3) and 1 (digit 8)
   * @throws IOException if a file cannot be read
   */
  public static Dataset readDataset(Path inputs, Path labels) throws IOException {
    return new Dataset(readImages(inputs), encodeLabels(readLabels(labels)));
  }

  /**
   * Writes a Kaggle submission with header {@code id,label}; the id is the row index, from 0.
   *
   * @param path output file
   * @param labels predicted labels in {0, 1}, in the order of the evaluation rows
   * @throws IOException if the file cannot be written
   * @throws IllegalArgumentException if a label is neither 0 nor 1
   */
  public static void writeSubmission(Path path, int[] labels) throws IOException {
    for (int i = 0; i < labels.length; i++) {
      if (labels[i] != 0 && labels[i] != 1) {
        throw new IllegalArgumentException("row " + i + ": label must be 0 or 1: " + labels[i]);
      }
    }
    OutputFiles.prepare(path);
    try (BufferedWriter out = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
      out.write("id,label\n");
      for (int i = 0; i < labels.length; i++) {
        out.write(i + "," + labels[i] + "\n");
      }
    }
  }

  private static String stripByteOrderMark(String line) {
    return !line.isEmpty() && line.charAt(0) == BYTE_ORDER_MARK ? line.substring(1) : line;
  }

  private static double[] parseRow(Path path, int lineNumber, String[] parts) {
    double[] row = new double[parts.length];
    for (int j = 0; j < parts.length; j++) {
      try {
        row[j] = Double.parseDouble(parts[j].trim());
      } catch (NumberFormatException e) {
        throw new IllegalArgumentException(
            path + ", line " + lineNumber + ", column " + (j + 1) + ": not a number", e);
      }
      if (!Double.isFinite(row[j])) {
        throw new IllegalArgumentException(
            path + ", line " + lineNumber + ", column " + (j + 1) + ": expected a finite number");
      }
    }
    return row;
  }

  private static boolean isNumeric(String s) {
    try {
      Double.parseDouble(s);
      return true;
    } catch (NumberFormatException e) {
      return false;
    }
  }
}
