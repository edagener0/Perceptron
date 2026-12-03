package pt.ualg.ia.perceptron.training;

import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Random;
import org.junit.jupiter.api.Test;
import pt.ualg.ia.perceptron.augmentation.RandomAugmenter;
import pt.ualg.ia.perceptron.data.CsvFiles;
import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.evaluation.Metrics;

/** Trains on the real dataset and checks the accuracy expected from the chosen design. */
class TrainingPipelineIntegrationTest {

  @Test
  void rawPixelPerceptronSeparatesThreesFromEights() throws IOException {
    Dataset all = CsvFiles.readDataset(Path.of("data/dataset.csv"), Path.of("data/labels.csv"));
    Dataset.Split split = all.stratifiedSplit(0.8, new Random(42));
    TrainingData data = TrainingData.of(split, RandomAugmenter.standard(), 2, 1);
    TrainingConfig config = TrainingConfig.builder().maxEpochs(40).augmentedCopies(1).build();
    TrainingResult r = new Trainer(config, RandomAugmenter.standard()).train(data, 1);
    var mild = new RandomAugmenter(0.5, 0.5).expand(split.validation(), 2, new Random(1));
    double original = Metrics.confusion(r.perceptron(), split.validation(), 0.5).accuracy();
    double augmented = Metrics.confusion(r.perceptron(), mild, 0.5).accuracy();
    double standard = Metrics.confusion(r.perceptron(), data.validationMonitor(), 0.5).accuracy();
    assertTrue(original >= 0.95, "original validation accuracy " + original);
    assertTrue(augmented >= 0.93, "augmented validation accuracy " + augmented);
    assertTrue(standard >= 0.85, "standard validation accuracy " + standard);
  }
}
