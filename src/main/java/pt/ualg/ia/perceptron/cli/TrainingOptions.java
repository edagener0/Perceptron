package pt.ualg.ia.perceptron.cli;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Random;
import pt.ualg.ia.perceptron.augmentation.Augmenter;
import pt.ualg.ia.perceptron.augmentation.MixedAugmenter;
import pt.ualg.ia.perceptron.augmentation.RandomAugmenter;
import pt.ualg.ia.perceptron.augmentation.ShiftFocusedAugmenter;
import pt.ualg.ia.perceptron.data.CsvFiles;
import pt.ualg.ia.perceptron.data.Dataset;
import pt.ualg.ia.perceptron.training.LossFunction;
import pt.ualg.ia.perceptron.training.Trainer;
import pt.ualg.ia.perceptron.training.TrainingConfig;
import pt.ualg.ia.perceptron.training.TrainingData;

/**
 * Options shared by the commands that train perceptrons, with the defaults selected by the
 * experiments described in the report.
 *
 * @param data path of {@code dataset.csv}
 * @param labels path of {@code labels.csv}
 * @param config gradient descent hyperparameters
 * @param augmenter augmentation of the training images
 * @param trainFraction fraction of each class used for training
 * @param splitSeed seed of the training/validation split
 * @param monitorCopies augmented copies per example in the monitoring sets
 */
record TrainingOptions(
    Path data,
    Path labels,
    TrainingConfig config,
    Augmenter augmenter,
    double trainFraction,
    long splitSeed,
    int monitorCopies) {

  static final int DEFAULT_MONITOR_COPIES = 10;

  /** Learning-rate warm-up, about one epoch of updates with the default settings. */
  static final int DEFAULT_WARMUP_STEPS = 250;

  /** Fraction of each class used for training when a command does not choose another default. */
  static final double DEFAULT_TRAIN_FRACTION = 0.8;

  private static final double DEFAULT_GEOMETRY = 0.82;
  private static final double DEFAULT_NOISE = 0.75;
  private static final RandomAugmenter MILD_VALIDATION = new RandomAugmenter(0.5, 0.5);

  /** Usage text of the shared options. */
  static final String USAGE =
      """
        --data PATH              training images (default data/dataset.csv)
        --labels PATH            training labels (default data/labels.csv)
        --loss NAME              smooth-accuracy, mse or cross-entropy (default smooth-accuracy)
        --learning-rate X        step size (default 0.03 for smooth-accuracy, 0.055 for mse or
                                 0.006 for cross-entropy)
        --momentum X             momentum in [0, 1) (default 0.9)
        --averaging X            retention of the moving weight average in [0, 1) (default 0.99)
        --warmup N               updates of linear learning-rate warm-up (default 250)
        --l2 X                   weight decay (default 0.0003)
        --batch-size N           examples per update (default 16)
        --max-epochs N           maximum epochs (default 70)
        --patience N             early stopping patience in epochs (default 15)
        --copies N               augmented copies per image and epoch (default 4)
        --augment-profile NAME   mixed, fixed or shift-focused (default mixed)
        --augment-geometry X     intensity of rotations, scaling, shear, shifts (default 0.82)
        --augment-noise X        intensity of the noise (default 0.75)
        --train-fraction X       fraction used for training (default 0.8)
        --split-seed N           seed of the training/validation split (default 42)
        --monitor-copies N       augmented copies in the MSE monitoring sets (default 10)
      """;

  /**
   * Reads the shared options, using the defaults for the absent ones.
   *
   * @param args parsed command line
   * @return options
   */
  static TrainingOptions from(Arguments args) {
    return from(args, LossFunction.SMOOTH_ACCURACY);
  }

  /**
   * Reads shared options with the caller's default training loss.
   *
   * @param args parsed command line
   * @param defaultLoss loss used when {@code --loss} is absent
   * @return options
   */
  static TrainingOptions from(Arguments args, LossFunction defaultLoss) {
    return from(args, defaultLoss, DEFAULT_TRAIN_FRACTION);
  }

  /**
   * Reads shared options with the caller's default training loss and training fraction.
   *
   * @param args parsed command line
   * @param defaultLoss loss used when {@code --loss} is absent
   * @param defaultTrainFraction fraction used when {@code --train-fraction} is absent
   * @return options
   */
  static TrainingOptions from(
      Arguments args, LossFunction defaultLoss, double defaultTrainFraction) {
    LossFunction loss = LossFunction.fromId(args.string("loss", defaultLoss.id()));
    double learningRate =
        switch (loss) {
          case SMOOTH_ACCURACY -> 0.03;
          case MSE -> 0.055;
          case CROSS_ENTROPY -> 0.006;
        };
    TrainingConfig defaults =
        TrainingConfig.builder()
            .learningRate(learningRate)
            .averaging(0.99)
            .warmupSteps(DEFAULT_WARMUP_STEPS)
            .l2(0.0003)
            .maxEpochs(70)
            .patience(15)
            .augmentedCopies(4)
            .build();
    TrainingConfig config =
        TrainingConfig.builder()
            .loss(loss)
            .learningRate(args.decimal("learning-rate", defaults.learningRate()))
            .momentum(args.decimal("momentum", defaults.momentum()))
            .averaging(args.decimal("averaging", defaults.averaging()))
            .warmupSteps(args.integer("warmup", defaults.warmupSteps()))
            .l2(args.decimal("l2", defaults.l2()))
            .batchSize(args.integer("batch-size", defaults.batchSize()))
            .maxEpochs(args.integer("max-epochs", defaults.maxEpochs()))
            .patience(args.integer("patience", defaults.patience()))
            .augmentedCopies(args.integer("copies", defaults.augmentedCopies()))
            .build();
    double geometry = args.decimal("augment-geometry", DEFAULT_GEOMETRY);
    double noise = args.decimal("augment-noise", DEFAULT_NOISE);
    Augmenter augmenter =
        switch (args.string("augment-profile", "mixed")) {
          case "mixed" -> new MixedAugmenter(geometry, noise);
          case "fixed" -> new RandomAugmenter(geometry, noise);
          case "shift-focused" -> new ShiftFocusedAugmenter(geometry, noise);
          default ->
              throw new IllegalArgumentException(
                  "--augment-profile must be mixed, fixed or shift-focused");
        };
    return new TrainingOptions(
        args.path("data", "data/dataset.csv"),
        args.path("labels", "data/labels.csv"),
        config,
        augmenter,
        args.decimal("train-fraction", defaultTrainFraction),
        args.integer("split-seed", 42),
        args.integer("monitor-copies", DEFAULT_MONITOR_COPIES));
  }

  /**
   * Loads the labelled dataset.
   *
   * @return original pixel values and their targets
   * @throws IOException if a file cannot be read
   */
  Dataset loadDataset() throws IOException {
    return CsvFiles.readDataset(data, labels);
  }

  /**
   * Splits the dataset into stratified training and validation parts.
   *
   * @param all labelled dataset
   * @param seed split seed
   * @return disjoint parts
   */
  Dataset.Split split(Dataset all, long seed) {
    return all.stratifiedSplit(trainFraction, new Random(seed));
  }

  /**
   * Builds the monitoring sets. They are always augmented with the standard ranges, so that runs
   * trained with different augmentation intensities are compared on the same data.
   *
   * @param split training and validation parts
   * @param seed seed of the monitoring augmentation
   * @return training data
   */
  TrainingData trainingData(Dataset.Split split, long seed) {
    return TrainingData.of(split, RandomAugmenter.standard(), monitorCopies, seed);
  }

  /**
   * Generates the fixed mild validation variants using only held-out originals.
   *
   * @param heldOut original validation images
   * @param seed seed of the validation augmentation
   * @return originals and mildly perturbed copies
   */
  Dataset mildValidation(Dataset heldOut, long seed) {
    return MILD_VALIDATION.expand(heldOut, monitorCopies, new Random(seed));
  }

  /**
   * Generates the fixed standard validation variants using only held-out originals.
   *
   * @param heldOut original validation images
   * @param seed seed of the validation augmentation
   * @return originals and copies perturbed with the standard intensity
   */
  Dataset standardValidation(Dataset heldOut, long seed) {
    return RandomAugmenter.standard().expand(heldOut, monitorCopies, new Random(seed));
  }

  /**
   * Creates a trainer with these options.
   *
   * @return trainer
   */
  Trainer trainer() {
    return new Trainer(config, augmenter);
  }
}
