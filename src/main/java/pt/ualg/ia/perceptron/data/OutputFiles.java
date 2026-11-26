package pt.ualg.ia.perceptron.data;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/** Helpers for files written by the application. */
public final class OutputFiles {

  private OutputFiles() {}

  /**
   * Creates the parent directories of a file that is about to be written.
   *
   * @param file file to be written
   * @return the same path, for chaining
   * @throws IOException if a directory cannot be created
   */
  public static Path prepare(Path file) throws IOException {
    Path parent = file.toAbsolutePath().getParent();
    if (parent != null) {
      Files.createDirectories(parent);
    }
    return file;
  }
}
