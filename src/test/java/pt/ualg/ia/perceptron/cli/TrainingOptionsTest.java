package pt.ualg.ia.perceptron.cli;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;
import pt.ualg.ia.perceptron.training.LossFunction;

class TrainingOptionsTest {

  @Test
  void usesTheLearningRateValidatedForTheSelectedLoss() {
    var defaults = TrainingOptions.from(new Arguments(new String[0], 0)).config();
    assertEquals(LossFunction.SMOOTH_ACCURACY, defaults.loss());
    assertEquals(0.03, defaults.learningRate());
    var mse = TrainingOptions.from(new Arguments(new String[] {"--loss", "mse"}, 0)).config();
    assertEquals(LossFunction.MSE, mse.loss());
    assertEquals(0.055, mse.learningRate());

    var crossEntropy =
        TrainingOptions.from(new Arguments(new String[] {"--loss", "cross-entropy"}, 0)).config();
    assertEquals(LossFunction.CROSS_ENTROPY, crossEntropy.loss());
    assertEquals(0.006, crossEntropy.learningRate());
  }

  @Test
  void keepsTheHistoricalExperimentDefaultsAndHonoursExplicitRates() {
    var experiment =
        TrainingOptions.from(new Arguments(new String[0], 0), LossFunction.CROSS_ENTROPY).config();
    assertEquals(LossFunction.CROSS_ENTROPY, experiment.loss());
    assertEquals(0.006, experiment.learningRate());

    var custom =
        TrainingOptions.from(new Arguments(new String[] {"--learning-rate", "0.025"}, 0)).config();
    assertEquals(LossFunction.SMOOTH_ACCURACY, custom.loss());
    assertEquals(0.025, custom.learningRate());
  }
}
