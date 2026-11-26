package pt.ualg.ia.perceptron.cli;

import java.nio.file.Path;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;

/**
 * Parsed command-line options of the form {@code --name value}.
 *
 * <p>Every option read through a getter is recorded, so that {@link #rejectUnused()} can report
 * misspelled options instead of silently ignoring them.
 */
final class Arguments {

  private final Map<String, String> options = new HashMap<>();
  private final Set<String> used = new HashSet<>();

  /**
   * Parses options.
   *
   * @param args arguments after the command name
   * @param from index of the first option
   * @throws IllegalArgumentException if an option has no value, is repeated or does not start with
   *     {@code --}
   */
  Arguments(String[] args, int from) {
    for (int i = from; i < args.length; i += 2) {
      String key = args[i];
      if (!key.startsWith("--") || key.length() == 2) {
        throw new IllegalArgumentException("expected an option like --name but got '" + key + "'");
      }
      if (i + 1 >= args.length) {
        throw new IllegalArgumentException("missing value for " + key);
      }
      if (options.put(key.substring(2), args[i + 1]) != null) {
        throw new IllegalArgumentException("repeated option " + key);
      }
    }
  }

  /**
   * Returns a text option.
   *
   * @param name option name without the leading dashes
   * @param defaultValue value returned when the option is absent
   * @return option value
   */
  String string(String name, String defaultValue) {
    used.add(name);
    return options.getOrDefault(name, defaultValue);
  }

  /**
   * Returns a file path option.
   *
   * @param name option name without the leading dashes
   * @param defaultValue path returned when the option is absent
   * @return option value as a path
   */
  Path path(String name, String defaultValue) {
    return Path.of(string(name, defaultValue));
  }

  /**
   * Returns an integer option.
   *
   * @param name option name without the leading dashes
   * @param defaultValue value returned when the option is absent
   * @return option value
   * @throws IllegalArgumentException if the value is not an integer
   */
  int integer(String name, int defaultValue) {
    String value = string(name, null);
    try {
      return value == null ? defaultValue : Integer.parseInt(value);
    } catch (NumberFormatException e) {
      throw new IllegalArgumentException("--" + name + " must be an integer: " + value, e);
    }
  }

  /**
   * Returns a numeric option.
   *
   * @param name option name without the leading dashes
   * @param defaultValue value returned when the option is absent
   * @return option value
   * @throws IllegalArgumentException if the value is not a number
   */
  double decimal(String name, double defaultValue) {
    String value = string(name, null);
    try {
      return value == null ? defaultValue : Double.parseDouble(value);
    } catch (NumberFormatException e) {
      throw new IllegalArgumentException("--" + name + " must be a number: " + value, e);
    }
  }

  /**
   * Fails if an option was given but never read, which usually means it is misspelled.
   *
   * @throws IllegalArgumentException naming the first unknown option
   */
  void rejectUnused() {
    for (String name : options.keySet()) {
      if (!used.contains(name)) {
        throw new IllegalArgumentException("unknown option --" + name);
      }
    }
  }
}
