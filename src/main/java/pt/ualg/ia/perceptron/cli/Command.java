package pt.ualg.ia.perceptron.cli;

import java.io.IOException;
import java.io.PrintStream;

/** Sub-command of the command-line interface. */
interface Command {

  /**
   * Returns the name typed on the command line.
   *
   * @return command name
   */
  String name();

  /**
   * Returns a one-line description followed by the accepted options.
   *
   * @return usage text
   */
  String usage();

  /**
   * Executes the command.
   *
   * @param args parsed options
   * @param out stream for the results
   * @throws IOException if a file cannot be read or written
   */
  void run(Arguments args, PrintStream out) throws IOException;
}
