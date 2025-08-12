package main

import (
	"fmt"
	"math"
	"math/rand"
	"time"

	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/stat/distuv"
)

// ActivationType represents the type of activation function
type ActivationType int

const (
	Tanh ActivationType = iota
	Sigmoid
	ReLU
)

// NeuralNet represents a fully-connected feedforward neural network
type NeuralNet struct {
	sizes     []int
	weights   []*mat.Dense // weight matrices: each W is (neurons, inputs)
	biases    []*mat.Dense // bias vectors: each b is (neurons, 1)
	rand      *rand.Rand
	hiddenAct ActivationType
	outputAct ActivationType
}

// Config holds neural network configuration parameters
type Config struct {
	Sizes            []int
	HiddenActivation ActivationType
	OutputActivation ActivationType
	WeightInitScale  float64
	RandomSeed       int64
}

// DefaultConfig returns a default configuration
func DefaultConfig(sizes []int) Config {
	return Config{
		Sizes:            sizes,
		HiddenActivation: Tanh,
		OutputActivation: Sigmoid,
		WeightInitScale:  1.0,
		RandomSeed:       time.Now().UnixNano(),
	}
}

// NewNeuralNet creates a new neural network with the given configuration
func NewNeuralNet(config Config) (*NeuralNet, error) {
	if len(config.Sizes) < 2 {
		return nil, fmt.Errorf("network must have at least 2 layers, got %d", len(config.Sizes))
	}

	for i, size := range config.Sizes {
		if size <= 0 {
			return nil, fmt.Errorf("layer %d size must be positive, got %d", i, size)
		}
	}

	rng := rand.New(rand.NewSource(config.RandomSeed))
	nn := &NeuralNet{
		sizes:     config.Sizes,
		rand:      rng,
		hiddenAct: config.HiddenActivation,
		outputAct: config.OutputActivation,
	}

	// Initialize weights and biases
	if err := nn.initializeWeights(config.WeightInitScale); err != nil {
		return nil, fmt.Errorf("failed to initialize weights: %w", err)
	}

	return nn, nil
}

// initializeWeights initializes network weights using Xavier/Glorot initialization
func (nn *NeuralNet) initializeWeights(scale float64) error {
	norm := distuv.Normal{Mu: 0, Sigma: 1, Src: nn.rand}

	for i := 1; i < len(nn.sizes); i++ {
		inputSize := nn.sizes[i-1]
		outputSize := nn.sizes[i]

		// Xavier initialization
		weightScale := scale / math.Sqrt(float64(inputSize))

		W := mat.NewDense(outputSize, inputSize, nil)
		b := mat.NewDense(outputSize, 1, nil)

		// Initialize weights
		for r := 0; r < outputSize; r++ {
			for c := 0; c < inputSize; c++ {
				W.Set(r, c, norm.Rand()*weightScale)
			}
			// Small bias initialization
			b.Set(r, 0, norm.Rand()*0.01)
		}

		nn.weights = append(nn.weights, W)
		nn.biases = append(nn.biases, b)
	}

	return nil
}

// FeedForward computes the network output for a given input
func (nn *NeuralNet) FeedForward(input *mat.Dense) (*mat.Dense, error) {
	if input == nil {
		return nil, fmt.Errorf("input cannot be nil")
	}

	inputRows, inputCols := input.Dims()
	if inputRows != nn.sizes[0] || inputCols != 1 {
		return nil, fmt.Errorf("input shape (%d,%d) doesn't match expected (%d,1)",
			inputRows, inputCols, nn.sizes[0])
	}

	activation := mat.DenseCopyOf(input)

	for i := 0; i < len(nn.weights); i++ {
		// Compute z = W*a + b
		z := &mat.Dense{}
		z.Mul(nn.weights[i], activation)
		z.Add(z, nn.biases[i])

		// Apply activation function
		if i == len(nn.weights)-1 {
			// Output layer
			activation = nn.applyActivation(z, nn.outputAct)
		} else {
			// Hidden layer
			activation = nn.applyActivation(z, nn.hiddenAct)
		}
	}

	return activation, nil
}

// TrainingConfig holds parameters for training
type TrainingConfig struct {
	Epochs        int
	BatchSize     int
	LearningRate  float64
	ValidationSet bool
	Verbose       bool
}

// DefaultTrainingConfig returns default training configuration
func DefaultTrainingConfig() TrainingConfig {
	return TrainingConfig{
		Epochs:       100,
		BatchSize:    32,
		LearningRate: 0.001,
		Verbose:      true,
	}
}

// TrainSGD trains the network using mini-batch stochastic gradient descent
func (nn *NeuralNet) TrainSGD(trainX, trainY []*mat.Dense, config TrainingConfig) error {
	if len(trainX) != len(trainY) {
		return fmt.Errorf("training data size mismatch: X=%d, Y=%d", len(trainX), len(trainY))
	}
	if len(trainX) == 0 {
		return fmt.Errorf("training data is empty")
	}

	N := len(trainX)
	indices := make([]int, N)
	for i := range indices {
		indices[i] = i
	}

	for epoch := 0; epoch < config.Epochs; epoch++ {
		// Shuffle training data
		nn.shuffleIndices(indices)

		// Mini-batch training
		for start := 0; start < N; start += config.BatchSize {
			end := min(start+config.BatchSize, N)
			if err := nn.trainBatch(trainX, trainY, indices[start:end], config.LearningRate); err != nil {
				return fmt.Errorf("error in epoch %d, batch %d-%d: %w", epoch, start, end, err)
			}
		}

		// Progress reporting
		if config.Verbose && (epoch%10 == 0 || epoch == config.Epochs-1) {
			loss, acc, err := nn.Evaluate(trainX, trainY)
			if err != nil {
				return fmt.Errorf("evaluation error at epoch %d: %w", epoch, err)
			}
			fmt.Printf("Epoch %4d/%d - loss: %.4f - acc: %.2f%%\n",
				epoch+1, config.Epochs, loss, acc*100)
		}
	}

	return nil
}

// trainBatch trains on a single batch
func (nn *NeuralNet) trainBatch(trainX, trainY []*mat.Dense, indices []int, lr float64) error {
	batchSize := len(indices)
	if batchSize == 0 {
		return fmt.Errorf("empty batch")
	}

	// Initialize gradient accumulators
	gradW := make([]*mat.Dense, len(nn.weights))
	gradB := make([]*mat.Dense, len(nn.biases))

	for i := range gradW {
		r, c := nn.weights[i].Dims()
		gradW[i] = mat.NewDense(r, c, nil)
		gradB[i] = mat.NewDense(nn.biases[i].RawMatrix().Rows, 1, nil)
	}

	// Accumulate gradients over batch
	for _, idx := range indices {
		dW, dB, err := nn.backpropagate(trainX[idx], trainY[idx])
		if err != nil {
			return fmt.Errorf("backpropagation error for sample %d: %w", idx, err)
		}

		for i := range dW {
			gradW[i].Add(gradW[i], dW[i])
			gradB[i].Add(gradB[i], dB[i])
		}
	}

	// Update parameters
	scale := lr / float64(batchSize)
	for i := range nn.weights {
		nn.updateWeights(nn.weights[i], gradW[i], -scale)
		nn.updateWeights(nn.biases[i], gradB[i], -scale)
	}

	return nil
}

// backpropagate computes gradients for a single training example
func (nn *NeuralNet) backpropagate(x, y *mat.Dense) ([]*mat.Dense, []*mat.Dense, error) {
	numLayers := len(nn.weights)

	// Forward pass - store activations and pre-activations
	activations := make([]*mat.Dense, numLayers+1)
	zValues := make([]*mat.Dense, numLayers)
	activations[0] = mat.DenseCopyOf(x)

	for i := 0; i < numLayers; i++ {
		// Compute z = W*a + b
		z := &mat.Dense{}
		z.Mul(nn.weights[i], activations[i])
		z.Add(z, nn.biases[i])
		zValues[i] = mat.DenseCopyOf(z)

		// Apply activation
		if i == numLayers-1 {
			activations[i+1] = nn.applyActivation(z, nn.outputAct)
		} else {
			activations[i+1] = nn.applyActivation(z, nn.hiddenAct)
		}
	}

	// Initialize gradients
	gradW := make([]*mat.Dense, numLayers)
	gradB := make([]*mat.Dense, numLayers)
	for i := range gradW {
		r, c := nn.weights[i].Dims()
		gradW[i] = mat.NewDense(r, c, nil)
		gradB[i] = mat.NewDense(nn.biases[i].RawMatrix().Rows, 1, nil)
	}

	// Backward pass
	// Output layer error (assuming sigmoid + binary cross-entropy)
	delta := &mat.Dense{}
	delta.Sub(activations[numLayers], y)

	// Output layer gradients
	gradW[numLayers-1] = nn.outerProduct(delta, activations[numLayers-1])
	gradB[numLayers-1] = mat.DenseCopyOf(delta)

	// Hidden layers
	for l := numLayers - 2; l >= 0; l-- {
		// Backpropagate error
		wT := &mat.Dense{}
		wT.CloneFrom(nn.weights[l+1])

		newDelta := &mat.Dense{}
		newDelta.Mul(wT.T(), delta)

		// Apply derivative of activation function
		activationDerivative := nn.applyActivationDerivative(zValues[l], nn.hiddenAct)
		newDelta = nn.elementwiseMultiply(newDelta, activationDerivative)

		// Compute gradients
		gradW[l] = nn.outerProduct(newDelta, activations[l])
		gradB[l] = mat.DenseCopyOf(newDelta)

		delta = newDelta
	}

	return gradW, gradB, nil
}

// Evaluate computes loss and accuracy on a dataset
func (nn *NeuralNet) Evaluate(X, Y []*mat.Dense) (float64, float64, error) {
	if len(X) != len(Y) {
		return 0, 0, fmt.Errorf("dataset size mismatch")
	}
	if len(X) == 0 {
		return 0, 0, fmt.Errorf("empty dataset")
	}

	totalLoss := 0.0
	correct := 0

	for i := 0; i < len(X); i++ {
		output, err := nn.FeedForward(X[i])
		if err != nil {
			return 0, 0, fmt.Errorf("forward pass error for sample %d: %w", i, err)
		}

		loss := nn.binaryCrossEntropy(output, Y[i])
		totalLoss += loss

		// Binary classification accuracy
		predicted := 0.0
		if output.At(0, 0) >= 0.5 {
			predicted = 1.0
		}
		if math.Abs(predicted-Y[i].At(0, 0)) < 1e-9 {
			correct++
		}
	}

	avgLoss := totalLoss / float64(len(X))
	accuracy := float64(correct) / float64(len(X))

	return avgLoss, accuracy, nil
}

// Activation functions and utilities

func (nn *NeuralNet) applyActivation(z *mat.Dense, actType ActivationType) *mat.Dense {
	r, c := z.Dims()
	result := mat.NewDense(r, c, nil)

	for i := 0; i < r; i++ {
		for j := 0; j < c; j++ {
			val := z.At(i, j)
			switch actType {
			case Tanh:
				result.Set(i, j, math.Tanh(val))
			case Sigmoid:
				result.Set(i, j, 1.0/(1.0+math.Exp(-val)))
			case ReLU:
				result.Set(i, j, math.Max(0, val))
			}
		}
	}
	return result
}

func (nn *NeuralNet) applyActivationDerivative(z *mat.Dense, actType ActivationType) *mat.Dense {
	r, c := z.Dims()
	result := mat.NewDense(r, c, nil)

	for i := 0; i < r; i++ {
		for j := 0; j < c; j++ {
			val := z.At(i, j)
			switch actType {
			case Tanh:
				t := math.Tanh(val)
				result.Set(i, j, 1.0-t*t)
			case Sigmoid:
				s := 1.0 / (1.0 + math.Exp(-val))
				result.Set(i, j, s*(1.0-s))
			case ReLU:
				if val > 0 {
					result.Set(i, j, 1.0)
				} else {
					result.Set(i, j, 0.0)
				}
			}
		}
	}
	return result
}

func (nn *NeuralNet) elementwiseMultiply(a, b *mat.Dense) *mat.Dense {
	ar, ac := a.Dims()
	br, bc := b.Dims()
	if ar != br || ac != bc {
		panic(fmt.Sprintf("elementwise multiply: shape mismatch (%d,%d) vs (%d,%d)", ar, ac, br, bc))
	}

	result := mat.NewDense(ar, ac, nil)
	for i := 0; i < ar; i++ {
		for j := 0; j < ac; j++ {
			result.Set(i, j, a.At(i, j)*b.At(i, j))
		}
	}
	return result
}

func (nn *NeuralNet) outerProduct(a, b *mat.Dense) *mat.Dense {
	ar, _ := a.Dims()
	br, _ := b.Dims()
	result := mat.NewDense(ar, br, nil)

	for i := 0; i < ar; i++ {
		for j := 0; j < br; j++ {
			result.Set(i, j, a.At(i, 0)*b.At(j, 0))
		}
	}
	return result
}

func (nn *NeuralNet) updateWeights(weights, gradient *mat.Dense, scale float64) {
	r, c := weights.Dims()
	for i := 0; i < r; i++ {
		for j := 0; j < c; j++ {
			current := weights.At(i, j)
			update := scale * gradient.At(i, j)
			weights.Set(i, j, current+update)
		}
	}
}

func (nn *NeuralNet) binaryCrossEntropy(predicted, actual *mat.Dense) float64 {
	p := nn.clamp(predicted.At(0, 0))
	y := actual.At(0, 0)
	return -(y*math.Log(p) + (1.0-y)*math.Log(1.0-p))
}

func (nn *NeuralNet) clamp(x float64) float64 {
	const epsilon = 1e-12
	return math.Max(epsilon, math.Min(1.0-epsilon, x))
}

func (nn *NeuralNet) shuffleIndices(indices []int) {
	for i := len(indices) - 1; i > 0; i-- {
		j := nn.rand.Intn(i + 1)
		indices[i], indices[j] = indices[j], indices[i]
	}
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// Dataset generation

// DatasetConfig holds dataset generation parameters
type DatasetConfig struct {
	SamplesPerClass int
	NoiseLevel      float64
	RandomSeed      int64
}

// GenerateGaussianDataset creates a binary classification dataset with two Gaussian clusters
func GenerateGaussianDataset(config DatasetConfig) ([]*mat.Dense, []*mat.Dense, error) {
	if config.SamplesPerClass <= 0 {
		return nil, nil, fmt.Errorf("samples per class must be positive, got %d", config.SamplesPerClass)
	}

	rng := rand.New(rand.NewSource(config.RandomSeed))
	norm := distuv.Normal{Mu: 0, Sigma: config.NoiseLevel, Src: rng}

	totalSamples := 2 * config.SamplesPerClass
	X := make([]*mat.Dense, 0, totalSamples)
	Y := make([]*mat.Dense, 0, totalSamples)

	// Generate class 0 samples (centered at (-1, -1))
	for i := 0; i < config.SamplesPerClass; i++ {
		x := -1.0 + norm.Rand()
		y := -1.0 + norm.Rand()
		X = append(X, mat.NewDense(2, 1, []float64{x, y}))
		Y = append(Y, mat.NewDense(1, 1, []float64{0}))
	}

	// Generate class 1 samples (centered at (1, 1))
	for i := 0; i < config.SamplesPerClass; i++ {
		x := 1.0 + norm.Rand()
		y := 1.0 + norm.Rand()
		X = append(X, mat.NewDense(2, 1, []float64{x, y}))
		Y = append(Y, mat.NewDense(1, 1, []float64{1}))
	}

	// Shuffle the dataset
	for i := len(X) - 1; i > 0; i-- {
		j := rng.Intn(i + 1)
		X[i], X[j] = X[j], X[i]
		Y[i], Y[j] = Y[j], Y[i]
	}

	return X, Y, nil
}

// SplitDataset splits data into training and testing sets
func SplitDataset(X, Y []*mat.Dense, trainRatio float64) ([]*mat.Dense, []*mat.Dense, []*mat.Dense, []*mat.Dense, error) {
	if len(X) != len(Y) {
		return nil, nil, nil, nil, fmt.Errorf("X and Y must have the same length")
	}
	if trainRatio <= 0 || trainRatio >= 1 {
		return nil, nil, nil, nil, fmt.Errorf("train ratio must be between 0 and 1, got %.2f", trainRatio)
	}

	trainSize := int(float64(len(X)) * trainRatio)

	trainX := X[:trainSize]
	trainY := Y[:trainSize]
	testX := X[trainSize:]
	testY := Y[trainSize:]

	return trainX, trainY, testX, testY, nil
}

func main() {
	fmt.Println("Training Neural Network on Gaussian Clusters Dataset")
	fmt.Println("===================================================")

	// Generate dataset
	dataConfig := DatasetConfig{
		SamplesPerClass: 200,
		NoiseLevel:      0.3,
		RandomSeed:      42,
	}

	X, Y, err := GenerateGaussianDataset(dataConfig)
	if err != nil {
		fmt.Printf("Error generating dataset: %v\n", err)
		return
	}

	// Split into train/test
	trainX, trainY, testX, testY, err := SplitDataset(X, Y, 0.8)
	if err != nil {
		fmt.Printf("Error splitting dataset: %v\n", err)
		return
	}

	fmt.Printf("Dataset: %d total samples (%d train, %d test)\n",
		len(X), len(trainX), len(testX))

	// Create network
	nnConfig := DefaultConfig([]int{2, 8, 1})
	nnConfig.RandomSeed = 123

	nn, err := NewNeuralNet(nnConfig)
	if err != nil {
		fmt.Printf("Error creating network: %v\n", err)
		return
	}

	// Train network
	trainConfig := DefaultTrainingConfig()
	trainConfig.Epochs = 200
	trainConfig.BatchSize = 16
	trainConfig.LearningRate = 0.001

	fmt.Println("\nTraining...")
	start := time.Now()

	if err := nn.TrainSGD(trainX, trainY, trainConfig); err != nil {
		fmt.Printf("Training error: %v\n", err)
		return
	}

	fmt.Printf("Training completed in %v\n", time.Since(start))

	// Evaluate on test set
	testLoss, testAcc, err := nn.Evaluate(testX, testY)
	if err != nil {
		fmt.Printf("Evaluation error: %v\n", err)
		return
	}

	fmt.Printf("\nTest Results:\n")
	fmt.Printf("Loss: %.4f\n", testLoss)
	fmt.Printf("Accuracy: %.2f%%\n", testAcc*100)

	// Show some predictions
	fmt.Println("\nSample Predictions (prediction, actual, x, y):")
	fmt.Println("----------------------------------------------")

	numSamples := min(10, len(testX))
	for i := 0; i < numSamples; i++ {
		output, err := nn.FeedForward(testX[i])
		if err != nil {
			fmt.Printf("Prediction error for sample %d: %v\n", i, err)
			continue
		}

		fmt.Printf("%.3f, %.0f, %6.3f, %6.3f\n",
			output.At(0, 0),
			testY[i].At(0, 0),
			testX[i].At(0, 0),
			testX[i].At(1, 0))
	}
}
