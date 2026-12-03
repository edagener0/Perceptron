package pt.ualg.ia.perceptron.preprocessing;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;
import pt.ualg.ia.perceptron.TestData;
import pt.ualg.ia.perceptron.augmentation.Transforms;
import pt.ualg.ia.perceptron.data.Dataset;

class PipelineTest {

  @Test
  void parsesEmptyPipelines() {
    assertTrue(Pipeline.parse("").steps().isEmpty());
    assertTrue(Pipeline.parse(" NONE ").steps().isEmpty());
    assertEquals("none", Pipeline.parse("none").toString());
  }

  @Test
  void parsesStepsSeparatedByCommasOrPlusSigns() {
    Pipeline p = Pipeline.parse("median+deskew,blur");
    assertEquals(
        List.of(PreprocessingStep.MEDIAN, PreprocessingStep.DESKEW, PreprocessingStep.BLUR),
        p.steps());
    assertEquals("median,deskew,blur", p.toString());
    assertEquals(p, Pipeline.parse(p.toString()));
    assertThrows(IllegalArgumentException.class, () -> Pipeline.parse("deskew,unknown"));
  }

  @Test
  void stepsAreImmutable() {
    List<PreprocessingStep> steps = new ArrayList<>(List.of(PreprocessingStep.CENTER));
    Pipeline p = new Pipeline(steps);
    steps.clear();
    assertEquals(1, p.steps().size());
  }

  @Test
  void clipsThenAppliesStepsInOrder() {
    double[] image = TestData.rectangle(0, 0, 4, 4);
    image[399] = 3.0;
    double[] expected =
        PreprocessingStep.CENTER.apply(
            PreprocessingStep.MEDIAN.apply(pt.ualg.ia.perceptron.image.Images.clip(image)));
    assertArrayEquals(expected, Pipeline.parse("median,center").apply(image));
    assertEquals(1.0, Pipeline.parse("none").apply(image)[399]);
  }

  @Test
  void appliesToMatricesAndDatasets() {
    Dataset d = TestData.bars(2, 1);
    Pipeline p = Pipeline.parse("center");
    double[][] rows = p.apply(d.inputs());
    Dataset out = p.apply(d);
    assertArrayEquals(rows[3], out.input(3));
    assertArrayEquals(d.targets(), out.targets());
  }

  @Test
  void shapeGridUsesFixedCoordinatesAndRejectsAlignmentSteps() {
    Pipeline shape = Pipeline.parse("shape-grid");
    assertTrue(shape.shape());
    assertEquals("shape-grid", shape.toString());
    assertEquals(shape, Pipeline.parse(shape.toString()));
    assertThrows(IllegalArgumentException.class, () -> Pipeline.parse("deskew,shape-grid"));
    assertThrows(IllegalArgumentException.class, () -> Pipeline.parse("shape-grid,deskew"));
    assertThrows(
        IllegalArgumentException.class,
        () -> new Pipeline(List.of(PreprocessingStep.CENTER), true));

    double[] image = TestData.rectangle(5, 6, 9, 10);
    assertArrayEquals(image, shape.applyImage(image));
    double[] features = shape.apply(image);
    assertEquals(218, features.length);
    assertTrue(Arrays.stream(features).allMatch(value -> value >= 0 && value <= 1));
    assertFalse(Arrays.equals(features, shape.apply(Transforms.translate(image, -2, 1))));
  }
}
