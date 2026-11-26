package pt.ualg.ia.perceptron.cli;

import java.util.function.IntConsumer;

/** Entry point of the application. */
public final class Main {

  private Main() {}

  /**
   * Runs the command line interface and terminates the JVM with a non-zero status on failure.
   *
   * @param args command name followed by its options; {@code help} lists them
   */
  public static void main(String[] args) {
    exitOnFailure(new Cli(System.out, System.err).run(args), System::exit);
  }

  /**
   * Calls {@code exit} with the status when it signals a failure.
   *
   * @param status exit status returned by {@link Cli#run(String...)}
   * @param exit action that terminates the process
   */
  static void exitOnFailure(int status, IntConsumer exit) {
    if (status != Cli.OK) {
      exit.accept(status);
    }
  }
}
