namespace VNeuron
{
	/// <summary>
	/// Manages artificial neuron data.
	/// </summary>
    public class Neuron
    {

		private double _learningRate;
		/// <summary>
		/// The collection of weights to test on.
		/// </summary>
        public double[] Weights { get; set; }
		/// <summary>
		/// The bias value used to determine what the preferred result is expected to be.
		/// </summary>
        public double Bias { get; set; }

		/// <summary>
		/// Creates a new instance of the <see cref="Neuron"/> class.
		/// </summary>
		/// <param name="name">The name to associate with the data.</param>
		/// <param name="weight">The weight of the data (How close it is to the actual result).</param>
		/// <param name="data">The data.</param>
		public Neuron(int inputDimension, double learningRate = 0.01)
        {
			_learningRate = learningRate;
			Random random = new();
			Weights = new double[inputDimension];
			for (int i = 0; i < inputDimension; i++)
				Weights[i] = random.NextDouble() - 0.5;
			Bias = random.NextDouble() - 0.5;
        }
		/// <summary>
		/// Attempts to predict the correct answer from the given data collection.
		/// </summary>
		/// <param name="x">The input vector/data in numerical form.</param>
		/// <returns>The closest weighted result.</returns>
		public double Predict(double[] x)
		{
			double sum = Bias;
			for (int i = 0; i < Weights.Length; i++)
				sum += Weights[i] * x[i];
			return sum;
		}
		/// <summary>
		/// Trains the neuron with the given data collection, and the given correct answer.
		/// </summary>
		/// <param name="x">The data collection to use.</param>
		/// <param name="yTrue">The correct/expected result.</param>
		public void Train(double[] x, double yTrue)
		{
			double yPrediction = Predict(x);
			double error = yPrediction - yTrue;
			for (int i = 0; i < Weights.Length; i++)
				Weights[i] -= _learningRate * (error * x[i]);
			Bias -= _learningRate * error;
		}

    }
}
