package pt.ualg.ia.perceptron.cli;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.nio.file.Path;
import org.junit.jupiter.api.Test;

class ArgumentsTest {

  @Test
  void readsTypedOptionsAndDefaults() {
    Arguments args =
        new Arguments(new String[] {"cmd", "--name", "x", "--n", "3", "--rate", "0.5"}, 1);
    assertEquals("x", args.string("name", "d"));
    assertEquals(3, args.integer("n", 0));
    assertEquals(0.5, args.decimal("rate", 0));
    assertEquals("d", args.string("absent", "d"));
    assertEquals(7, args.integer("absent-int", 7));
    assertEquals(1.5, args.decimal("absent-dec", 1.5));
    assertEquals(Path.of("a/b"), args.path("p", "a/b"));
    args.rejectUnused();
  }

  @Test
  void rejectsMalformedCommandLines() {
    assertThrows(IllegalArgumentException.class, () -> new Arguments(new String[] {"x"}, 0));
    assertThrows(IllegalArgumentException.class, () -> new Arguments(new String[] {"--", "x"}, 0));
    assertThrows(IllegalArgumentException.class, () -> new Arguments(new String[] {"--a"}, 0));
    assertThrows(
        IllegalArgumentException.class,
        () -> new Arguments(new String[] {"--a", "1", "--a", "2"}, 0));
  }

  @Test
  void rejectsInvalidNumbers() {
    Arguments args = new Arguments(new String[] {"--n", "x", "--r", "y"}, 0);
    assertThrows(IllegalArgumentException.class, () -> args.integer("n", 0));
    assertThrows(IllegalArgumentException.class, () -> args.decimal("r", 0));
  }

  @Test
  void rejectsUnusedOptions() {
    Arguments args = new Arguments(new String[] {"--typo", "1"}, 0);
    assertThrows(IllegalArgumentException.class, args::rejectUnused);
  }
}
