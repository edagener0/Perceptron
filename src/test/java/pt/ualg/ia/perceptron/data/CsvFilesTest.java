package pt.ualg.ia.perceptron.data;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import pt.ualg.ia.perceptron.TestData;

class CsvFilesTest {

  @TempDir Path dir;

  private Path write(String name, String content) throws IOException {
    return Files.writeString(dir.resolve(name), content);
  }

  @Test
  void readsMatrixSkippingByteOrderMarkHeaderAndBlankLines() throws IOException {
    Path p = write("m.csv", "﻿id,label\n\n1, 2\n3,4\n\n");
    double[][] m = CsvFiles.readMatrix(p);
    assertEquals(2, m.length);
    assertArrayEquals(new double[] {1, 2}, m[0]);
    assertArrayEquals(new double[] {3, 4}, m[1]);
  }

  @Test
  void readsMatrixWithByteOrderMarkBeforeNumbers() throws IOException {
    assertArrayEquals(new double[] {5}, CsvFiles.readMatrix(write("b.csv", "﻿5\n"))[0]);
  }

  @Test
  void rejectsRaggedRowsAndNonNumbers() throws IOException {
    Path ragged = write("r.csv", "1,2\n3\n");
    assertThrows(IllegalArgumentException.class, () -> CsvFiles.readMatrix(ragged));
    Path text = write("t.csv", "1,2\n3,x\n");
    assertThrows(IllegalArgumentException.class, () -> CsvFiles.readMatrix(text));
  }

  @Test
  void readsLabelsFromTheLastColumn() throws IOException {
    assertArrayEquals(
        new int[] {3, 8}, CsvFiles.readLabels(write("l.csv", "id,label\n0,3\n1,8\n")));
  }

  @Test
  void rejectsNonIntegerLabels() throws IOException {
    Path fraction = write("f.csv", "3.5\n");
    assertThrows(IllegalArgumentException.class, () -> CsvFiles.readLabels(fraction));
    Path nan = write("n.csv", "NaN\n");
    assertThrows(IllegalArgumentException.class, () -> CsvFiles.readLabels(nan));
    for (String overflows : new String[] {"2147483648", "-2147483649"}) {
      Path tooLarge = write("overflow.csv", overflows + "\n");
      assertThrows(IllegalArgumentException.class, () -> CsvFiles.readLabels(tooLarge));
    }
  }

  @Test
  void encodesThreeAsZeroAndEightAsOne() {
    assertArrayEquals(new double[] {0, 1, 0}, CsvFiles.encodeLabels(new int[] {3, 8, 3}));
    assertThrows(IllegalArgumentException.class, () -> CsvFiles.encodeLabels(new int[] {5}));
  }

  @Test
  void preservesPixelValuesEvenOutsideTheUnitInterval() throws IOException {
    Dataset original = TestData.bars(2, 1);
    Path[] files = TestData.writeCsv(dir, original);
    Files.writeString(files[0], Files.readString(files[0]).replaceFirst("^0\\.0", "-0.5"));
    Dataset read = CsvFiles.readDataset(files[0], files[1]);
    assertEquals(4, read.size());
    assertEquals(-0.5, read.input(0)[0]);
    assertArrayEquals(original.targets(), read.targets());
  }

  @Test
  void rejectsMissingPixelsAndEmptyImages() throws IOException {
    Path shortRow = write("short.csv", "0,1\n");
    Path empty = write("empty.csv", "");
    assertThrows(IllegalArgumentException.class, () -> CsvFiles.readImages(shortRow));
    assertThrows(IllegalArgumentException.class, () -> CsvFiles.readImages(empty));
  }

  @Test
  void writesSubmissionWithHeaderAndIds() throws IOException {
    Path out = dir.resolve("sub/submission.csv");
    CsvFiles.writeSubmission(out, new int[] {0, 1, 1});
    assertEquals("id,label\n0,0\n1,1\n2,1\n", Files.readString(out));
  }

  @Test
  void rejectsLabelsOtherThanZeroAndOne() {
    Path out = dir.resolve("bad.csv");
    assertThrows(
        IllegalArgumentException.class, () -> CsvFiles.writeSubmission(out, new int[] {0, 2}));
  }
}
