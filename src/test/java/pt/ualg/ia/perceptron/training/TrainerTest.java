package pt.ualg.ia.perceptron.training;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;
import pt.ualg.ia.perceptron.TestData;
import pt.ualg.ia.perceptron.augmentation.Augmenter;
import pt.ualg.ia.perceptron.augmentation.RandomAugmenter;
import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.evaluation.Metrics;

class TrainerTest {

  @Test
  void monitorsAndSavesTheMovingAverageOfTheWeights() {
    Dataset one = new Dataset(new double[][] {{1}}, new double[] {1});
    TrainingData data = new TrainingData(one, one, one);
    TrainingConfig config =
        TrainingConfig.builder()
            .learningRate(1)
            .momentum(0)
            .l2(0)
            .initScale(0)
            .maxEpochs(1)
            .augmentedCopies(0)
            .averaging(0.75)
            .build();
    TrainingResult result = new Trainer(config, Augmenter.NONE).train(data, 7);
    assertArrayEquals(new double[] {0.125, 0.125}, result.perceptron().weights());
    assertEquals(1, result.history().bestEpoch());
    assertEquals(Metrics.mse(result.perceptron(), one), result.validationMse());
  }

  private static TrainingData data() {
    Dataset.Split split = TestData.bars(30, 1).stratifiedSplit(0.8, new Random(2));
    return TrainingData.of(split, Augmenter.NONE, 0, 3);
  }

  @Test
  void learnsLinearlySeparableProblem() {
    for (LossFunction loss : LossFunction.values()) {
      TrainingConfig config =
          TrainingConfig.builder()
              .loss(loss)
              .learningRate(0.5)
              .augmentedCopies(0)
              .maxEpochs(60)
              .build();
      TrainingData data = data();
      TrainingResult r = new Trainer(config, Augmenter.NONE).train(data, 7);
      assertEquals(
          1.0,
          Metrics.confusion(r.perceptron(), data.validationMonitor(), 0.5).accuracy(),
          loss.id());
      assertTrue(r.validationMse() < r.history().validationMse()[0]);
      assertEquals(7, r.seed());
    }
  }

  @Test
  void stopsAfterMaxEpochs() {
    TrainingConfig config = TrainingConfig.builder().maxEpochs(3).augmentedCopies(1).build();
    Trainer trainer = new Trainer(config, RandomAugmenter.standard());
    TrainingResult r = trainer.train(data(), 1);
    assertEquals(3, r.history().epochs());
    assertSame(config, trainer.config());
  }

  @Test
  void stopsEarlyWhenValidationDoesNotImprove() {
    TrainingConfig config =
        TrainingConfig.builder()
            .learningRate(1e-9)
            .momentum(0)
            .minDelta(1)
            .patience(2)
            .augmentedCopies(0)
            .build();
    TrainingResult r = new Trainer(config, Augmenter.NONE).train(data(), 1);
    assertEquals(0, r.history().bestEpoch());
    assertEquals(2, r.history().epochs());
  }

  @Test
  void isReproducible() {
    TrainingConfig config = TrainingConfig.builder().maxEpochs(4).build();
    Trainer trainer = new Trainer(config, RandomAugmenter.standard());
    TrainingData data = data();
    assertEquals(trainer.train(data, 5).perceptron(), trainer.train(data, 5).perceptron());
  }

  @Test
  void multiStartSortsRunsByValidationMse() {
    TrainingConfig config = TrainingConfig.builder().maxEpochs(5).augmentedCopies(0).build();
    MultiStartTrainer trainer = new MultiStartTrainer(new Trainer(config, Augmenter.NONE));
    List<TrainingResult> results = trainer.trainAll(data(), 10, 4);
    assertEquals(4, results.size());
    for (int i = 1; i < results.size(); i++) {
      assertTrue(results.get(i - 1).validationMse() <= results.get(i).validationMse());
    }
    assertThrows(IllegalArgumentException.class, () -> trainer.trainAll(data(), 1, 0));
  }

  @Test
  void warmupKeepsTheFirstUpdatesSmall() {
    TrainingConfig base =
        TrainingConfig.builder()
            .learningRate(0.5)
            .momentum(0)
            .augmentedCopies(0)
            .maxEpochs(1)
            .initScale(0)
            .build();
    TrainingData data = data();
    double plain = norm(new Trainer(base, Augmenter.NONE).train(data, 3).perceptron().weights());
    double warmed =
        norm(
            new Trainer(base.toBuilder().warmupSteps(1000).build(), Augmenter.NONE)
                .train(data, 3)
                .perceptron()
                .weights());
    assertTrue(warmed < plain, warmed + " should be below " + plain);
  }

  private static double norm(double[] w) {
    double sum = 0;
    for (double v : w) {
      sum += v * v;
    }
    return Math.sqrt(sum);
  }
}
