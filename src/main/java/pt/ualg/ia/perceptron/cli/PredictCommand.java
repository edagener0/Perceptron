package pt.ualg.ia.perceptron.cli;

import java.io.IOException;
import java.io.PrintStream;
import java.nio.file.Path;
import pt.ualg.ia.perceptron.data.CsvFiles;
import pt.ualg.ia.perceptron.model.Model;
import pt.ualg.ia.perceptron.model.ModelFile;

/** Classifies the images of an unlabelled CSV file and writes a Kaggle submission. */
final class PredictCommand implements Command {

  private static final String USAGE =
      """
      predict    classify evalX.csv and write the Kaggle submission (id,label)
        --model PATH             trained model (default models/model-shape.properties)
        --input PATH             images to classify (default evalX.csv)
        --output PATH            submission file (default submission.csv)
      """;

  /** Creates the command. */
  PredictCommand() {
    // Stateless: options are parsed on each run.
  }

  @Override
  public String name() {
    return "predict";
  }

  @Override
  public String usage() {
    return USAGE;
  }

  @Override
  public void run(Arguments args, PrintStream out) throws IOException {
    Path modelPath = args.path("model", ModelFile.DEFAULT_PATH);
    Path input = args.path("input", "evalX.csv");
    Path output = args.path("output", "submission.csv");
    args.rejectUnused();

    Model model = ModelFile.load(modelPath);
    int[] labels = model.predict(CsvFiles.readMatrix(input));
    CsvFiles.writeSubmission(output, labels);
    int eights = 0;
    for (int label : labels) {
      eights += label;
    }
    out.printf(
        "%d images classified: %d as digit 3, %d as digit 8%n",
        labels.length, labels.length - eights, eights);
    out.println("submission saved to " + output);
  }
}
