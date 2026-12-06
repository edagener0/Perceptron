package pt.ualg.ia.perceptron.training;

/**
 * Hyperparameters of mini-batch stochastic gradient descent with momentum, L2 regularisation,
 * on-line data augmentation and early stopping.
 *
 * @param learningRate step size {@code eta}
 * @param momentum fraction of the previous update added to the current one, in [0, 1)
 * @param l2 weight decay coefficient {@code lambda}; the bias is not decayed
 * @param batchSize examples per weight update (1 gives the classic on-line delta rule)
 * @param maxEpochs upper bound on the number of passes through the training set
 * @param patience epochs without validation improvement tolerated before stopping
 * @param minDelta minimum decrease of the validation MSE that counts as an improvement
 * @param augmentedCopies freshly augmented copies of each training image generated every epoch
 * @param loss loss function minimised
 * @param initScale weights are initialised uniformly in {@code [-initScale, initScale]}
 * @param averaging fraction of the previous moving average retained after a mini-batch
 * @param warmupSteps updates over which the learning rate grows linearly to its full value
 */
public record TrainingConfig(
    double learningRate,
    double momentum,
    double l2,
    int batchSize,
    int maxEpochs,
    int patience,
    double minDelta,
    int augmentedCopies,
    LossFunction loss,
    double initScale,
    double averaging,
    int warmupSteps) {

  /**
   * Creates a configuration after validating every hyperparameter.
   *
   * @throws IllegalArgumentException if a value is out of range
   */
  public TrainingConfig {
    require(learningRate > 0 && Double.isFinite(learningRate), "learningRate must be > 0");
    require(momentum >= 0 && momentum < 1, "momentum must be in [0, 1)");
    require(l2 >= 0 && Double.isFinite(l2), "l2 must be >= 0");
    require(batchSize >= 1, "batchSize must be >= 1");
    require(maxEpochs >= 1, "maxEpochs must be >= 1");
    require(patience >= 1, "patience must be >= 1");
    require(minDelta >= 0, "minDelta must be >= 0");
    require(augmentedCopies >= 0, "augmentedCopies must be >= 0");
    require(loss != null, "loss is required");
    require(initScale >= 0 && Double.isFinite(initScale), "initScale must be >= 0");
    require(averaging >= 0 && averaging < 1, "averaging must be in [0, 1)");
    require(warmupSteps >= 0, "warmupSteps must be >= 0");
  }

  /**
   * Returns a builder initialised with the default hyperparameters.
   *
   * @return builder
   */
  public static Builder builder() {
    return new Builder();
  }

  /**
   * Returns a builder initialised with this configuration.
   *
   * @return builder
   */
  public Builder toBuilder() {
    return new Builder()
        .learningRate(learningRate)
        .momentum(momentum)
        .l2(l2)
        .batchSize(batchSize)
        .maxEpochs(maxEpochs)
        .patience(patience)
        .minDelta(minDelta)
        .augmentedCopies(augmentedCopies)
        .loss(loss)
        .initScale(initScale)
        .averaging(averaging)
        .warmupSteps(warmupSteps);
  }

  private static void require(boolean condition, String message) {
    if (!condition) {
      throw new IllegalArgumentException(message);
    }
  }

  /** Fluent builder of {@link TrainingConfig}. */
  public static final class Builder {
    private double learningRate = 0.01;
    private double momentum = 0.9;
    private double l2 = 1e-4;
    private int batchSize = 16;
    private int maxEpochs = 300;
    private int patience = 30;
    private double minDelta = 1e-6;
    private int augmentedCopies = 8;
    private LossFunction loss = LossFunction.CROSS_ENTROPY;
    private double initScale = 0.01;
    private double averaging;
    private int warmupSteps;

    private Builder() {}

    /**
     * Sets the learning rate.
     *
     * @param value step size
     * @return this builder
     */
    public Builder learningRate(double value) {
      learningRate = value;
      return this;
    }

    /**
     * Sets the momentum.
     *
     * @param value momentum in [0, 1)
     * @return this builder
     */
    public Builder momentum(double value) {
      momentum = value;
      return this;
    }

    /**
     * Sets the L2 coefficient.
     *
     * @param value weight decay
     * @return this builder
     */
    public Builder l2(double value) {
      l2 = value;
      return this;
    }

    /**
     * Sets the mini-batch size.
     *
     * @param value examples per update
     * @return this builder
     */
    public Builder batchSize(int value) {
      batchSize = value;
      return this;
    }

    /**
     * Sets the maximum number of epochs.
     *
     * @param value epochs
     * @return this builder
     */
    public Builder maxEpochs(int value) {
      maxEpochs = value;
      return this;
    }

    /**
     * Sets the early stopping patience.
     *
     * @param value epochs without improvement
     * @return this builder
     */
    public Builder patience(int value) {
      patience = value;
      return this;
    }

    /**
     * Sets the minimum improvement of the validation MSE.
     *
     * @param value minimum decrease
     * @return this builder
     */
    public Builder minDelta(double value) {
      minDelta = value;
      return this;
    }

    /**
     * Sets the number of augmented copies generated per epoch.
     *
     * @param value copies per training image
     * @return this builder
     */
    public Builder augmentedCopies(int value) {
      augmentedCopies = value;
      return this;
    }

    /**
     * Sets the loss function.
     *
     * @param value loss
     * @return this builder
     */
    public Builder loss(LossFunction value) {
      loss = value;
      return this;
    }

    /**
     * Sets the initial weight scale.
     *
     * @param value half-width of the uniform initialisation interval
     * @return this builder
     */
    public Builder initScale(double value) {
      initScale = value;
      return this;
    }

    /**
     * Sets the retention of the exponential moving average of the weights.
     *
     * @param value retention in [0, 1), with 0 selecting the latest update
     * @return this builder
     */
    public Builder averaging(double value) {
      averaging = value;
      return this;
    }

    /**
     * Sets the learning-rate warm-up.
     *
     * @param value updates over which the learning rate grows linearly, 0 for none
     * @return this builder
     */
    public Builder warmupSteps(int value) {
      warmupSteps = value;
      return this;
    }

    /**
     * Builds the configuration.
     *
     * @return validated configuration
     */
    public TrainingConfig build() {
      return new TrainingConfig(
          learningRate,
          momentum,
          l2,
          batchSize,
          maxEpochs,
          patience,
          minDelta,
          augmentedCopies,
          loss,
          initScale,
          averaging,
          warmupSteps);
    }
  }
}
