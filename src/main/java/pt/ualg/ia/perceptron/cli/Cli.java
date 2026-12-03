package pt.ualg.ia.perceptron.cli;

import java.io.IOException;
import java.io.PrintStream;
import java.util.List;

/** Command-line interface: dispatches to the sub-commands and maps failures to exit codes. */
public final class Cli {

  /** Exit code of a successful execution. */
  public static final int OK = 0;

  /** Exit code when a file cannot be read or written. */
  public static final int IO_ERROR = 1;

  /** Exit code when the command line or an input file is invalid. */
  public static final int USAGE_ERROR = 2;

  private final PrintStream out;
  private final PrintStream err;
  private final List<Command> commands =
      List.of(
          new TrainCommand(),
          new PredictCommand(),
          new EvaluateCommand(),
          new StressCommand(),
          new ExperimentCommand(),
          new CrossValidationCommand(),
          new SearchCommand(System::nanoTime),
          new PreviewCommand());

  /**
   * Creates the interface.
   *
   * @param out stream for results
   * @param err stream for error messages
   */
  public Cli(PrintStream out, PrintStream err) {
    this.out = out;
    this.err = err;
  }

  /**
   * Executes a command line.
   *
   * @param args command name followed by its options
   * @return {@link #OK}, {@link #IO_ERROR} or {@link #USAGE_ERROR}
   */
  public int run(String... args) {
    if (args.length == 0 || "help".equals(args[0]) || "--help".equals(args[0])) {
      printUsage(out);
      return args.length == 0 ? USAGE_ERROR : OK;
    }
    Command command =
        commands.stream().filter(c -> c.name().equals(args[0])).findFirst().orElse(null);
    if (command == null) {
      err.println("error: unknown command '" + args[0] + "'");
      printUsage(err);
      return USAGE_ERROR;
    }
    try {
      command.run(new Arguments(args, 1), out);
      return OK;
    } catch (IllegalArgumentException e) {
      err.println("error: " + e.getMessage());
      err.print(command.usage());
      return USAGE_ERROR;
    } catch (IOException e) {
      err.println("error: " + e);
      return IO_ERROR;
    }
  }

  private void printUsage(PrintStream stream) {
    stream.println("usage: perceptron <command> [--option value ...]");
    stream.println();
    for (Command c : commands) {
      stream.print(c.usage());
      stream.println();
    }
  }
}
