package main

import (
	"encoding/json"
	"fmt"
	"log"
	"math"
	"math/rand"
	"os"
	"sort"
	"time"

	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/stat"
)

// ----------------- MLP DEFINITION -----------------

type MLP struct {
	sizes       []int
	ws          []*mat.Dense
	bs          []*mat.Dense
	activations []ActivationType
	weightCount int
}

type ActivationType int

const (
	TANH ActivationType = iota
	SIGMOID
	RELU
	LEAKY_RELU
)

func NewMLP(sizes []int, activations []ActivationType, seed int64) *MLP {
	if len(activations) != len(sizes)-1 {
		log.Fatal("Number of activations must equal number of layers - 1")
	}

	rng := rand.New(rand.NewSource(seed))
	n := &MLP{sizes: sizes, activations: activations}

	weightCount := 0
	for l := 1; l < len(sizes); l++ {
		W := mat.NewDense(sizes[l], sizes[l-1], nil)
		b := mat.NewDense(sizes[l], 1, nil)

		// Xavier/Glorot initialization
		var scale float64
		if activations[l-1] == RELU || activations[l-1] == LEAKY_RELU {
			// He initialization for ReLU
			scale = math.Sqrt(2.0 / float64(sizes[l-1]))
		} else {
			// Xavier for tanh/sigmoid
			scale = math.Sqrt(1.0 / float64(sizes[l-1]))
		}

		for i := 0; i < sizes[l]; i++ {
			for j := 0; j < sizes[l-1]; j++ {
				W.Set(i, j, rng.NormFloat64()*scale)
			}
			b.Set(i, 0, rng.NormFloat64()*0.01) // Small bias initialization
		}
		n.ws = append(n.ws, W)
		n.bs = append(n.bs, b)

		weightCount += sizes[l]*sizes[l-1] + sizes[l] // weights + biases
	}
	n.weightCount = weightCount
	return n
}

func (nn *MLP) forward(x *mat.Dense) []*mat.Dense {
	a := x
	acts := []*mat.Dense{x}
	for i := 0; i < len(nn.ws); i++ {
		var z mat.Dense
		z.Mul(nn.ws[i], a)
		z.Add(&z, nn.bs[i])
		a = applyActivation(&z, nn.activations[i])
		acts = append(acts, a)
	}
	return acts
}

func (nn *MLP) backprop(x, y *mat.Dense) ([]*mat.Dense, []*mat.Dense) {
	L := len(nn.ws)
	acts := nn.forward(x)

	// Store z values for derivative computation
	zs := make([]*mat.Dense, L)
	a := x
	for i := 0; i < L; i++ {
		var z mat.Dense
		z.Mul(nn.ws[i], a)
		z.Add(&z, nn.bs[i])
		zCopy := mat.DenseCopyOf(&z)
		zs[i] = zCopy
		a = applyActivation(&z, nn.activations[i])
	}

	dWs := make([]*mat.Dense, L)
	dBs := make([]*mat.Dense, L)
	for i := 0; i < L; i++ {
		dWs[i] = mat.NewDense(nn.ws[i].RawMatrix().Rows, nn.ws[i].RawMatrix().Cols, nil)
		dBs[i] = mat.NewDense(nn.bs[i].RawMatrix().Rows, 1, nil)
	}

	// Output layer error (assuming sigmoid output for binary classification)
	var delta mat.Dense
	delta.Sub(acts[L], y)

	// Gradient for output layer
	outer := outerProduct(&delta, acts[L-1])
	dWs[L-1].Add(dWs[L-1], outer)
	dBs[L-1].Add(dBs[L-1], &delta)

	// Backpropagate error
	deltaCur := &delta
	for l := L - 2; l >= 0; l-- {
		var wNextT mat.Dense
		wNextT.CloneFrom(nn.ws[l+1])
		var tmp mat.Dense
		tmp.Mul(wNextT.T(), deltaCur)

		derivative := activationDerivative(zs[l], nn.activations[l])
		deltaNew := elemMul(&tmp, derivative)

		outer := outerProduct(deltaNew, acts[l])
		dWs[l].Add(dWs[l], outer)
		dBs[l].Add(dBs[l], deltaNew)
		deltaCur = deltaNew
	}
	return dWs, dBs
}

func (nn *MLP) trainBatch(Xs, Ys []*mat.Dense, batchSize int, epochs int, lr float64, verbose bool) {
	N := len(Xs)
	numBatches := (N + batchSize - 1) / batchSize

	for e := 0; e < epochs; e++ {
		// Shuffle data
		indices := make([]int, N)
		for i := range indices {
			indices[i] = i
		}
		rand.Shuffle(N, func(i, j int) { indices[i], indices[j] = indices[j], indices[i] })

		for b := 0; b < numBatches; b++ {
			start := b * batchSize
			end := start + batchSize
			if end > N {
				end = N
			}

			// Accumulate gradients for batch
			batchDWs := make([]*mat.Dense, len(nn.ws))
			batchDBs := make([]*mat.Dense, len(nn.bs))

			for l := 0; l < len(nn.ws); l++ {
				batchDWs[l] = mat.NewDense(nn.ws[l].RawMatrix().Rows, nn.ws[l].RawMatrix().Cols, nil)
				batchDBs[l] = mat.NewDense(nn.bs[l].RawMatrix().Rows, 1, nil)
			}

			for i := start; i < end; i++ {
				idx := indices[i]
				dW, dB := nn.backprop(Xs[idx], Ys[idx])
				for l := 0; l < len(nn.ws); l++ {
					batchDWs[l].Add(batchDWs[l], dW[l])
					batchDBs[l].Add(batchDBs[l], dB[l])
				}
			}

			// Apply gradients (average over batch)
			batchSizeFloat := float64(end - start)
			for l := 0; l < len(nn.ws); l++ {
				scaleAndAdd(nn.ws[l], batchDWs[l], -lr/batchSizeFloat)
				scaleAndAdd(nn.bs[l], batchDBs[l], -lr/batchSizeFloat)
			}
		}

		if verbose && (e%10 == 0 || e == epochs-1) {
			loss := nn.avgLoss(Xs, Ys)
			acc := nn.accuracy(Xs, Ys)
			fmt.Printf("Epoch %d, Loss=%.4f, Accuracy=%.2f%%\n", e, loss, acc*100)
		}
	}
}

func (nn *MLP) avgLoss(Xs, Ys []*mat.Dense) float64 {
	N := len(Xs)
	total := 0.0
	for i := 0; i < N; i++ {
		out := nn.forward(Xs[i])[len(nn.ws)]
		total += binaryCrossEntropy(out, Ys[i])
	}
	return total / float64(N)
}

func (nn *MLP) accuracy(Xs, Ys []*mat.Dense) float64 {
	correct := 0
	for i := 0; i < len(Xs); i++ {
		out := nn.forward(Xs[i])[len(nn.ws)]
		predicted := 0.0
		if out.At(0, 0) > 0.5 {
			predicted = 1.0
		}
		if predicted == Ys[i].At(0, 0) {
			correct++
		}
	}
	return float64(correct) / float64(len(Xs))
}

// ----------------- ACTIVATION FUNCTIONS -----------------

func applyActivation(z *mat.Dense, actType ActivationType) *mat.Dense {
	r, c := z.Dims()
	out := mat.NewDense(r, c, nil)

	for i := 0; i < r; i++ {
		for j := 0; j < c; j++ {
			val := z.At(i, j)
			switch actType {
			case TANH:
				out.Set(i, j, math.Tanh(val))
			case SIGMOID:
				out.Set(i, j, 1.0/(1.0+math.Exp(-val)))
			case RELU:
				out.Set(i, j, math.Max(0, val))
			case LEAKY_RELU:
				if val > 0 {
					out.Set(i, j, val)
				} else {
					out.Set(i, j, 0.01*val)
				}
			}
		}
	}
	return out
}

func activationDerivative(z *mat.Dense, actType ActivationType) *mat.Dense {
	r, c := z.Dims()
	out := mat.NewDense(r, c, nil)

	for i := 0; i < r; i++ {
		for j := 0; j < c; j++ {
			val := z.At(i, j)
			switch actType {
			case TANH:
				t := math.Tanh(val)
				out.Set(i, j, 1.0-t*t)
			case SIGMOID:
				s := 1.0 / (1.0 + math.Exp(-val))
				out.Set(i, j, s*(1.0-s))
			case RELU:
				if val > 0 {
					out.Set(i, j, 1.0)
				} else {
					out.Set(i, j, 0.0)
				}
			case LEAKY_RELU:
				if val > 0 {
					out.Set(i, j, 1.0)
				} else {
					out.Set(i, j, 0.01)
				}
			}
		}
	}
	return out
}

// ----------------- WEIGHTS UTILITIES -----------------

func (nn *MLP) getWeightsVector() []float64 {
	w := make([]float64, 0, nn.weightCount)
	for _, W := range nn.ws {
		w = append(w, matToSlice(W)...)
	}
	for _, b := range nn.bs {
		w = append(w, matToSlice(b)...)
	}
	return w
}

func (nn *MLP) setWeightsVector(v []float64) {
	if len(v) != nn.weightCount {
		log.Fatalf("Weight vector length mismatch: expected %d, got %d", nn.weightCount, len(v))
	}

	idx := 0
	for _, W := range nn.ws {
		r, c := W.Dims()
		for i := 0; i < r; i++ {
			for j := 0; j < c; j++ {
				W.Set(i, j, v[idx])
				idx++
			}
		}
	}
	for _, b := range nn.bs {
		r, c := b.Dims()
		for i := 0; i < r; i++ {
			for j := 0; j < c; j++ {
				b.Set(i, j, v[idx])
				idx++
			}
		}
	}
}

func matToSlice(m *mat.Dense) []float64 {
	r, c := m.Dims()
	s := make([]float64, 0, r*c)
	for i := 0; i < r; i++ {
		for j := 0; j < c; j++ {
			s = append(s, m.At(i, j))
		}
	}
	return s
}

// ----------------- IMPROVED PCA WITH NORMALIZATION -----------------

func PCA(data [][]float64, k int) ([][]float64, [][]float64, []float64, []float64) {
	rows := len(data)
	if rows == 0 {
		return nil, nil, nil, nil
	}
	cols := len(data[0])

	X := mat.NewDense(rows, cols, nil)
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			X.Set(i, j, data[i][j])
		}
	}

	// Center the data
	means := make([]float64, cols)
	stds := make([]float64, cols)
	for j := 0; j < cols; j++ {
		col := mat.Col(nil, j, X)
		means[j] = stat.Mean(col, nil)
		stds[j] = stat.StdDev(col, nil)
		if stds[j] == 0 {
			stds[j] = 1 // Avoid division by zero
		}

		// Standardize
		for i := 0; i < rows; i++ {
			standardized := (X.At(i, j) - means[j]) / stds[j]
			X.Set(i, j, standardized)
		}
	}

	// Compute covariance matrix
	var cov mat.SymDense
	stat.CovarianceMatrix(&cov, X, nil)

	// Eigendecomposition
	var eig mat.EigenSym
	ok := eig.Factorize(&cov, true)
	if !ok {
		log.Fatal("PCA eigendecomposition failed")
	}

	values := eig.Values(nil)
	vectors := mat.NewDense(cols, cols, nil)
	eig.VectorsTo(vectors)

	// Sort by eigenvalue (descending)
	type eigenPair struct {
		val float64
		vec []float64
	}
	pairs := make([]eigenPair, cols)
	for i, v := range values {
		pairs[i] = eigenPair{v, mat.Col(nil, i, vectors)}
	}
	sort.Slice(pairs, func(i, j int) bool {
		return pairs[i].val > pairs[j].val
	})

	// Keep top k components
	components := make([][]float64, k)
	eigenvalues := make([]float64, k)
	for i := 0; i < k; i++ {
		components[i] = pairs[i].vec
		eigenvalues[i] = pairs[i].val
	}

	// Project data
	proj := make([][]float64, rows)
	for i := 0; i < rows; i++ {
		proj[i] = make([]float64, k)
		for j := 0; j < k; j++ {
			sum := 0.0
			for d := 0; d < cols; d++ {
				sum += X.At(i, d) * components[j][d]
			}
			proj[i][j] = sum
		}
	}
	return proj, components, eigenvalues, means
}

// ----------------- LOSS LANDSCAPE ANALYSIS -----------------

type LossLandscapeConfig struct {
	NumPoints         int     `json:"num_points"`
	PerturbationScale float64 `json:"perturbation_scale"`
	PCDimensions      int     `json:"pc_dimensions"`
	GridResolution    int     `json:"grid_resolution"`
	OutputFormat      string  `json:"output_format"` // "txt", "json", "both"
}

func (nn *MLP) generateLossLandscape(Xs, Ys []*mat.Dense, config LossLandscapeConfig) {
	fmt.Printf("Generating loss landscape with %d points...\n", config.NumPoints)
	start := time.Now()

	baseWeights := nn.getWeightsVector()
	points := make([][]float64, 0, config.NumPoints)

	// Add the original trained point
	baseLoss := nn.avgLoss(Xs, Ys)
	points = append(points, append(baseWeights, baseLoss))

	// Generate perturbed weight sets
	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	for i := 1; i < config.NumPoints; i++ {
		perturbedWeights := make([]float64, len(baseWeights))
		for j, w := range baseWeights {
			perturbedWeights[j] = w + rng.NormFloat64()*config.PerturbationScale
		}

		nn.setWeightsVector(perturbedWeights)
		loss := nn.avgLoss(Xs, Ys)
		points = append(points, append(perturbedWeights, loss))

		if (i+1)%50 == 0 {
			fmt.Printf("Generated %d/%d points\n", i+1, config.NumPoints)
		}
	}

	// Restore original weights
	nn.setWeightsVector(baseWeights)

	// Separate weights and losses
	weightsOnly := make([][]float64, len(points))
	losses := make([]float64, len(points))
	for i, point := range points {
		weightsOnly[i] = point[:len(point)-1]
		losses[i] = point[len(point)-1]
	}

	// Perform PCA
	fmt.Printf("Performing PCA to reduce from %d to %d dimensions...\n", len(baseWeights), config.PCDimensions)
	projected, components, eigenvalues, means := PCA(weightsOnly, config.PCDimensions)

	// Calculate explained variance
	totalVar := 0.0
	for _, ev := range eigenvalues {
		totalVar += ev
	}

	fmt.Printf("PCA Analysis:\n")
	for i, ev := range eigenvalues {
		fmt.Printf("  PC%d: %.2f%% of variance (eigenvalue: %.6f)\n", i+1, 100*ev/totalVar, ev)
	}

	// Save results
	nn.saveLossLandscape(projected, losses, components, eigenvalues, means, config)

	fmt.Printf("Loss landscape generation completed in %v\n", time.Since(start))
	fmt.Printf("Loss range: %.6f to %.6f\n", minFloat64(losses), maxFloat64(losses))
}

func (nn *MLP) saveLossLandscape(projected [][]float64, losses []float64, components [][]float64, eigenvalues []float64, means []float64, config LossLandscapeConfig) {
	if config.OutputFormat == "txt" || config.OutputFormat == "both" {
		nn.saveTxtFormat(projected, losses)
	}

	if config.OutputFormat == "json" || config.OutputFormat == "both" {
		nn.saveJsonFormat(projected, losses, components, eigenvalues, means, config)
	}
}

func (nn *MLP) saveTxtFormat(projected [][]float64, losses []float64) {
	f, err := os.Create("loss_landscape.txt")
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()

	fmt.Fprintf(f, "# Loss landscape data: PC1 PC2 Loss\n")
	for i := 0; i < len(projected); i++ {
		fmt.Fprintf(f, "%.6f %.6f %.6f\n", projected[i][0], projected[i][1], losses[i])
	}
	fmt.Println("Saved loss landscape to loss_landscape.txt")
}

func (nn *MLP) saveJsonFormat(projected [][]float64, losses []float64, components [][]float64, eigenvalues []float64, means []float64, config LossLandscapeConfig) {
	data := map[string]interface{}{
		"metadata": map[string]interface{}{
			"num_points":         len(projected),
			"perturbation_scale": config.PerturbationScale,
			"pc_dimensions":      config.PCDimensions,
			"network_topology":   nn.sizes,
			"weight_count":       nn.weightCount,
			"explained_variance": eigenvalues,
			"total_variance":     sumFloat64(eigenvalues),
		},
		"pca_components": components,
		"pca_means":      means,
		"data": map[string]interface{}{
			"projected_weights": projected,
			"losses":            losses,
		},
	}

	f, err := os.Create("loss_landscape.json")
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()

	encoder := json.NewEncoder(f)
	encoder.SetIndent("", "  ")
	if err := encoder.Encode(data); err != nil {
		log.Fatal(err)
	}
	fmt.Println("Saved detailed loss landscape to loss_landscape.json")
}

// ----------------- HELPER FUNCTIONS -----------------

func elemMul(a, b *mat.Dense) *mat.Dense {
	ar, ac := a.Dims()
	out := mat.NewDense(ar, ac, nil)
	for i := 0; i < ar; i++ {
		for j := 0; j < ac; j++ {
			out.Set(i, j, a.At(i, j)*b.At(i, j))
		}
	}
	return out
}

func outerProduct(a, b *mat.Dense) *mat.Dense {
	ar, _ := a.Dims()
	br, _ := b.Dims()
	out := mat.NewDense(ar, br, nil)
	for i := 0; i < ar; i++ {
		for j := 0; j < br; j++ {
			out.Set(i, j, a.At(i, 0)*b.At(j, 0))
		}
	}
	return out
}

func scaleAndAdd(W, grad *mat.Dense, scale float64) {
	r, c := W.Dims()
	for i := 0; i < r; i++ {
		for j := 0; j < c; j++ {
			W.Set(i, j, W.At(i, j)+scale*grad.At(i, j))
		}
	}
}

func binaryCrossEntropy(a, y *mat.Dense) float64 {
	ai := clamp(a.At(0, 0))
	yi := y.At(0, 0)
	return -(yi*math.Log(ai) + (1.0-yi)*math.Log(1.0-ai))
}

func clamp(x float64) float64 {
	if x < 1e-15 {
		return 1e-15
	}
	if x > 1-1e-15 {
		return 1 - 1e-15
	}
	return x
}

func minFloat64(slice []float64) float64 {
	if len(slice) == 0 {
		return 0
	}
	min := slice[0]
	for _, v := range slice[1:] {
		if v < min {
			min = v
		}
	}
	return min
}

func maxFloat64(slice []float64) float64 {
	if len(slice) == 0 {
		return 0
	}
	max := slice[0]
	for _, v := range slice[1:] {
		if v > max {
			max = v
		}
	}
	return max
}

func sumFloat64(slice []float64) float64 {
	sum := 0.0
	for _, v := range slice {
		sum += v
	}
	return sum
}

// ----------------- DATASET GENERATION -----------------

func makeDataset(n int, noiseLevel float64) ([]*mat.Dense, []*mat.Dense) {
	rng := rand.New(rand.NewSource(42))

	norm := func(muX, muY float64) (float64, float64) {
		return muX + rng.NormFloat64()*noiseLevel, muY + rng.NormFloat64()*noiseLevel
	}

	Xs := make([]*mat.Dense, 0, 2*n)
	Ys := make([]*mat.Dense, 0, 2*n)

	// Class 0: centered at (-1, -1)
	for i := 0; i < n; i++ {
		x, y := norm(-1, -1)
		Xs = append(Xs, mat.NewDense(2, 1, []float64{x, y}))
		Ys = append(Ys, mat.NewDense(1, 1, []float64{0}))
	}

	// Class 1: centered at (1, 1)
	for i := 0; i < n; i++ {
		x, y := norm(1, 1)
		Xs = append(Xs, mat.NewDense(2, 1, []float64{x, y}))
		Ys = append(Ys, mat.NewDense(1, 1, []float64{1}))
	}

	return Xs, Ys
}

func makeComplexDataset(n int) ([]*mat.Dense, []*mat.Dense) {
	rng := rand.New(rand.NewSource(42))

	Xs := make([]*mat.Dense, 0, 2*n)
	Ys := make([]*mat.Dense, 0, 2*n)

	// XOR-like pattern
	for i := 0; i < n/2; i++ {
		// Class 0: corners (-1,-1) and (1,1)
		if i%2 == 0 {
			x := -1 + rng.NormFloat64()*0.3
			y := -1 + rng.NormFloat64()*0.3
			Xs = append(Xs, mat.NewDense(2, 1, []float64{x, y}))
		} else {
			x := 1 + rng.NormFloat64()*0.3
			y := 1 + rng.NormFloat64()*0.3
			Xs = append(Xs, mat.NewDense(2, 1, []float64{x, y}))
		}
		Ys = append(Ys, mat.NewDense(1, 1, []float64{0}))
	}

	for i := 0; i < n/2; i++ {
		// Class 1: corners (-1,1) and (1,-1)
		if i%2 == 0 {
			x := -1 + rng.NormFloat64()*0.3
			y := 1 + rng.NormFloat64()*0.3
			Xs = append(Xs, mat.NewDense(2, 1, []float64{x, y}))
		} else {
			x := 1 + rng.NormFloat64()*0.3
			y := -1 + rng.NormFloat64()*0.3
			Xs = append(Xs, mat.NewDense(2, 1, []float64{x, y}))
		}
		Ys = append(Ys, mat.NewDense(1, 1, []float64{1}))
	}

	return Xs, Ys
}

// ----------------- MAIN -----------------

func main() {
	fmt.Println("Neural Network Loss Landscape Visualization")
	fmt.Println("==========================================")

	// Generate dataset
	Xs, Ys := makeDataset(200, 0.3)
	fmt.Printf("Generated dataset with %d samples\n", len(Xs))

	// Create and train network
	activations := []ActivationType{TANH, TANH, SIGMOID} // Hidden layers use tanh, output uses sigmoid
	nn := NewMLP([]int{2, 16, 8, 1}, activations, 123)
	fmt.Printf("Created network with architecture: %v\n", nn.sizes)
	fmt.Printf("Total parameters: %d\n", nn.weightCount)

	// Train the network
	fmt.Println("\nTraining network...")
	nn.trainBatch(Xs, Ys, 32, 200, 0.01, true)

	finalAcc := nn.accuracy(Xs, Ys)
	fmt.Printf("\nFinal training accuracy: %.2f%%\n", finalAcc*100)

	// Generate loss landscape
	config := LossLandscapeConfig{
		NumPoints:         500,
		PerturbationScale: 0.1,
		PCDimensions:      2,
		GridResolution:    50,
		OutputFormat:      "both",
	}

	fmt.Println("\nGenerating loss landscape...")
	nn.generateLossLandscape(Xs, Ys, config)

	fmt.Println("\nDone! Check loss_landscape.txt and loss_landscape.json for results.")
	fmt.Println("You can visualize the results using your favorite plotting tool (matplotlib, gnuplot, etc.)")
}
