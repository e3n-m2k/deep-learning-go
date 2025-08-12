package main

import (
	"fmt"
	"log"
	"math/rand"
	"sort"
	"time"

	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/stat"
)

// PCA performs Principal Component Analysis.
// X should be an (n_samples × n_features) matrix.
// Returns projected data (n_samples × k), eigenvectors (n_features × k), and eigenvalues (length k).
func PCA(X *mat.Dense, k int) (*mat.Dense, *mat.Dense, []float64) {
	rows, cols := X.Dims()
	if k > cols {
		log.Fatalf("PCA: k=%d cannot be larger than number of features=%d", k, cols)
	}

	// Step 1: Center the data
	means := make([]float64, cols)
	for j := 0; j < cols; j++ {
		col := mat.Col(nil, j, X)
		means[j] = stat.Mean(col, nil)
		for i := 0; i < rows; i++ {
			X.Set(i, j, X.At(i, j)-means[j])
		}
	}

	// Step 2: Covariance matrix (features × features)
	var cov mat.SymDense
	stat.CovarianceMatrix(&cov, X, nil)

	// Step 3: Eigen decomposition
	var eig mat.EigenSym
	ok := eig.Factorize(&cov, true)
	if !ok {
		log.Fatal("Eigen decomposition failed")
	}
	values := eig.Values(nil)
	vectors := mat.NewDense(cols, cols, nil) // Create a zero matrix of the right size.
	eig.VectorsTo(vectors)

	// Step 4: Sort eigenvalues/vectors by descending eigenvalue
	type eigPair struct {
		value  float64
		vector []float64
	}
	pairs := make([]eigPair, len(values))
	for i, v := range values {
		pairs[i] = eigPair{v, mat.Col(nil, i, vectors)}
	}
	sort.Slice(pairs, func(i, j int) bool {
		return pairs[i].value > pairs[j].value
	})

	// Step 5: Select top-k eigenvectors
	eigVals := make([]float64, k)
	projMat := mat.NewDense(cols, k, nil)
	for i := 0; i < k; i++ {
		eigVals[i] = pairs[i].value
		for j := 0; j < cols; j++ {
			projMat.Set(j, i, pairs[i].vector[j])
		}
	}

	// Step 6: Project data
	var projected mat.Dense
	projected.Mul(X, projMat)

	return &projected, projMat, eigVals
}

func main() {
	rand.Seed(time.Now().UnixNano())

	// Create synthetic dataset: 100 samples, 3 features
	data := make([]float64, 0, 100*3)
	for i := 0; i < 100; i++ {
		// Correlated variables
		x := rand.NormFloat64()
		y := 2*x + rand.NormFloat64()*0.1
		z := x - y + rand.NormFloat64()*0.5
		data = append(data, x, y, z)
	}
	X := mat.NewDense(100, 3, data)

	// Perform PCA to reduce to 2D
	projected, components, eigenvalues := PCA(X, 2)

	fmt.Println("Eigenvalues:", eigenvalues)
	fmt.Println("Principal components (columns):\n", mat.Formatted(components, mat.Prefix("  "), mat.Excerpt(0)))
	fmt.Println("\nFirst 5 projected samples:\n", mat.Formatted(projected.Slice(0, 5, 0, 2), mat.Prefix("  "), mat.Excerpt(0)))
}
