package pt.ualg.ia.perceptron.evaluation;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;
import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.model.Model;
import pt.ualg.ia.perceptron.model.Perceptron;

class ValidationMetricsTest {

  @Test
  void measuresTheSameClassifierWithItsConfiguredThreshold() {
    Model model = new Model(new Perceptron(new double[401]), 0.6);
    double[][] images = {new double[400], new double[400]};
    Dataset original = new Dataset(images, new double[] {0, 0});
    Dataset mild = new Dataset(images, new double[] {0, 1});
    Dataset standard = new Dataset(images, new double[] {1, 1});
    assertEquals(
        new ValidationMetrics(0.25, 1, 0.5, 0),
        ValidationMetrics.measure(model, original, mild, standard));
  }
}
