package pt.ualg.ia.perceptron.cli;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

class MainTest {

  @Test
  void helpDoesNotExit() {
    Main.main(new String[] {"help"});
  }

  @Test
  void exitsOnlyOnFailure() {
    List<Integer> exits = new ArrayList<>();
    Main.exitOnFailure(Cli.OK, exits::add);
    Main.exitOnFailure(Cli.USAGE_ERROR, exits::add);
    assertEquals(List.of(Cli.USAGE_ERROR), exits);
  }
}
