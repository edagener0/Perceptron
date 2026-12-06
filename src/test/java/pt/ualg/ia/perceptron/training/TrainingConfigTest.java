package pt.ualg.ia.perceptron.training;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.List;
import java.util.function.UnaryOperator;
import org.junit.jupiter.api.Test;

class TrainingConfigTest {

  @Test
  void builderSetsEveryField() {
    TrainingConfig c =
        TrainingConfig.builder()
            .learningRate(0.2)
            .momentum(0.5)
            .l2(0.01)
            .batchSize(8)
            .maxEpochs(10)
            .patience(3)
            .minDelta(0.001)
            .augmentedCopies(2)
            .loss(LossFunction.MSE)
            .initScale(0.1)
            .averaging(0.8)
            .warmupSteps(5)
            .build();
    assertEquals(
        new TrainingConfig(0.2, 0.5, 0.01, 8, 10, 3, 0.001, 2, LossFunction.MSE, 0.1, 0.8, 5), c);
    assertEquals(c, c.toBuilder().build());
  }

  @Test
  void rejectsOutOfRangeValues() {
    List<UnaryOperator<TrainingConfig.Builder>> invalid =
        List.of(
            b -> b.learningRate(0),
            b -> b.learningRate(Double.POSITIVE_INFINITY),
            b -> b.momentum(-0.1),
            b -> b.momentum(1),
            b -> b.l2(-1),
            b -> b.l2(Double.POSITIVE_INFINITY),
            b -> b.batchSize(0),
            b -> b.warmupSteps(-1),
            b -> b.maxEpochs(0),
            b -> b.patience(0),
            b -> b.minDelta(-1),
            b -> b.augmentedCopies(-1),
            b -> b.loss(null),
            b -> b.initScale(-1),
            b -> b.initScale(Double.POSITIVE_INFINITY),
            b -> b.averaging(-0.1),
            b -> b.averaging(1));
    for (UnaryOperator<TrainingConfig.Builder> change : invalid) {
      TrainingConfig.Builder builder = change.apply(TrainingConfig.builder());
      assertThrows(IllegalArgumentException.class, builder::build);
    }
  }
}
