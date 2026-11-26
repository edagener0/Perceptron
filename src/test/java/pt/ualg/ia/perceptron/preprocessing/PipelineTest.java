package pt.ualg.ia.perceptron.preprocessing;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import pt.ualg.ia.perceptron.TestData;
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
}
