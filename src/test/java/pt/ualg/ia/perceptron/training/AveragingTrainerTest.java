package pt.ualg.ia.perceptron.training;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;
import pt.ualg.ia.perceptron.TestData;
import pt.ualg.ia.perceptron.augmentation.Augmenter;
import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.evaluation.Metrics;
import pt.ualg.ia.perceptron.model.Perceptron;

class AveragingTrainerTest {

  private static final Dataset BARS = TestData.bars(30, 1);

  private static TrainingData data(long seed) {
    return TrainingData.of(BARS.stratifiedSplit(0.8, new Random(seed)), Augmenter.NONE, 0, seed);
  }

  @Test
  void averagesWeightsElementWise() {
    Perceptron a = new Perceptron(new double[] {1, 2, 3});
    Perceptron b = new Perceptron(new double[] {3, -2, 5});
    assertArrayEquals(
        new double[] {2, 0, 4}, AveragingTrainer.average(List.of(a, b)).weights(), 1e-12);
  }

  @Test
  void rejectsEmptyOrInconsistentLists() {
    assertThrows(IllegalArgumentException.class, () -> AveragingTrainer.average(List.of()));
    List<Perceptron> mixed =
        List.of(new Perceptron(new double[] {1, 2}), new Perceptron(new double[] {1, 2, 3}));
    assertThrows(IllegalArgumentException.class, () -> AveragingTrainer.average(mixed));
  }

  @Test
  void trainsMembersOnTheirOwnSplitsAndAveragesThem() {
    TrainingConfig config =
        TrainingConfig.builder().learningRate(0.5).augmentedCopies(0).maxEpochs(30).build();
    List<Long> seeds = new ArrayList<>();
    AveragingTrainer.AveragedResult result =
        new AveragingTrainer(new Trainer(config, Augmenter.NONE))
            .train(
                seed -> {
                  synchronized (seeds) {
                    seeds.add(seed);
                  }
                  return data(seed);
                },
                5,
                3);
    assertEquals(3, result.members().size());
    assertEquals(List.of(5L, 6L, 7L), result.members().stream().map(TrainingResult::seed).toList());
    assertEquals(3, seeds.size());
    assertArrayEquals(
        AveragingTrainer.average(result.members().stream().map(TrainingResult::perceptron).toList())
            .weights(),
        result.perceptron().weights(),
        1e-12);
    assertEquals(1.0, Metrics.confusion(result.perceptron(), BARS, 0.5).accuracy());
  }

  @Test
  void copiesTheMemberList() {
    List<TrainingResult> members = new ArrayList<>();
    AveragingTrainer.AveragedResult result =
        new AveragingTrainer.AveragedResult(new Perceptron(new double[] {0, 1}), members);
    members.add(null);
    assertEquals(0, result.members().size());
  }

  @Test
  void rejectsNonPositiveMemberCount() {
    AveragingTrainer trainer =
        new AveragingTrainer(new Trainer(TrainingConfig.builder().build(), Augmenter.NONE));
    assertThrows(
        IllegalArgumentException.class, () -> trainer.train(AveragingTrainerTest::data, 1, 0));
  }
}
