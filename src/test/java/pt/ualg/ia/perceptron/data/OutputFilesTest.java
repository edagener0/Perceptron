package pt.ualg.ia.perceptron.data;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class OutputFilesTest {

  @TempDir Path dir;

  @Test
  void createsMissingParentDirectories() throws IOException {
    Path file = dir.resolve("a/b/c.txt");
    assertEquals(file, OutputFiles.prepare(file));
    assertTrue(Files.isDirectory(dir.resolve("a/b")));
  }

  @Test
  void acceptsPathsWithoutParent() throws IOException {
    Path root = dir.getRoot();
    assertEquals(root, OutputFiles.prepare(root));
  }
}
