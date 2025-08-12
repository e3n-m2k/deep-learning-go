package main

import (
	"fmt"
	"math"
	"math/rand/v2"
)

// Variable represents a node in the computational graph
type Variable struct {
	value    float64
	gradient float64
	backward func() // backward pass function
	children []*Variable
	name     string // for debugging
}

// NewVariable creates a new variable (leaf node)
func NewVariable(value float64, name ...string) *Variable {
	var varName string
	if len(name) > 0 {
		varName = name[0]
	}
	return &Variable{
		value:    value,
		gradient: 0.0,
		backward: func() {}, // leaf nodes have empty backward
		children: nil,
		name:     varName,
	}
}

// NewConstant creates a constant (doesn't participate in gradient computation)
func NewConstant(value float64) *Variable {
	return &Variable{
		value:    value,
		gradient: 0.0,
		backward: func() {},
		children: nil,
		name:     "const",
	}
}

// Value returns the current value
func (v *Variable) Value() float64 {
	return v.value
}

// Grad returns the current gradient
func (v *Variable) Grad() float64 {
	return v.gradient
}

// ZeroGrad clears gradients (important for multiple backward passes)
func (v *Variable) ZeroGrad() {
	v.gradient = 0.0
	for _, child := range v.children {
		child.ZeroGrad()
	}
}

// Backward performs backpropagation from this node
func (v *Variable) Backward() {
	// Topological sort to ensure proper gradient flow
	visited := make(map[*Variable]bool)
	var topo []*Variable

	var buildTopo func(*Variable)
	buildTopo = func(node *Variable) {
		if visited[node] {
			return
		}
		visited[node] = true

		for _, child := range node.children {
			buildTopo(child)
		}
		topo = append(topo, node)
	}

	buildTopo(v)

	// Set gradient of output to 1 (dout/dout = 1)
	v.gradient = 1.0

	// Propagate gradients backward through the graph
	for i := len(topo) - 1; i >= 0; i-- {
		topo[i].backward()
	}
}

// String provides a string representation
func (v *Variable) String() string {
	if v.name != "" {
		return fmt.Sprintf("Variable(%s: val=%.4f, grad=%.4f)", v.name, v.value, v.gradient)
	}
	return fmt.Sprintf("Variable(val=%.4f, grad=%.4f)", v.value, v.gradient)
}

// Arithmetic Operations

// Add implements addition
func (v *Variable) Add(other *Variable) *Variable {
	result := &Variable{
		value:    v.value + other.value,
		gradient: 0.0,
		children: []*Variable{v, other},
		name:     "add",
	}

	result.backward = func() {
		v.gradient += result.gradient     // d(a+b)/da = 1
		other.gradient += result.gradient // d(a+b)/db = 1
	}

	return result
}

// Sub implements subtraction
func (v *Variable) Sub(other *Variable) *Variable {
	result := &Variable{
		value:    v.value - other.value,
		gradient: 0.0,
		children: []*Variable{v, other},
		name:     "sub",
	}

	result.backward = func() {
		v.gradient += result.gradient     // d(a-b)/da = 1
		other.gradient -= result.gradient // d(a-b)/db = -1
	}

	return result
}

// Mul implements multiplication
func (v *Variable) Mul(other *Variable) *Variable {
	result := &Variable{
		value:    v.value * other.value,
		gradient: 0.0,
		children: []*Variable{v, other},
		name:     "mul",
	}

	result.backward = func() {
		v.gradient += other.value * result.gradient // d(ab)/da = b
		other.gradient += v.value * result.gradient // d(ab)/db = a
	}

	return result
}

// Div implements division
func (v *Variable) Div(other *Variable) *Variable {
	if math.Abs(other.value) < 1e-15 {
		panic("division by zero")
	}

	result := &Variable{
		value:    v.value / other.value,
		gradient: 0.0,
		children: []*Variable{v, other},
		name:     "div",
	}

	result.backward = func() {
		v.gradient += result.gradient / other.value                               // d(a/b)/da = 1/b
		other.gradient -= result.gradient * v.value / (other.value * other.value) // d(a/b)/db = -a/b²
	}

	return result
}

// Pow implements power (for constant exponents)
func (v *Variable) Pow(n float64) *Variable {
	result := &Variable{
		value:    math.Pow(v.value, n),
		gradient: 0.0,
		children: []*Variable{v},
		name:     fmt.Sprintf("pow%.1f", n),
	}

	result.backward = func() {
		v.gradient += n * math.Pow(v.value, n-1) * result.gradient // d(x^n)/dx = n*x^(n-1)
	}

	return result
}

// Convenience methods for scalar operations

// AddScalar adds a scalar constant
func (v *Variable) AddScalar(c float64) *Variable {
	return v.Add(NewConstant(c))
}

// MulScalar multiplies by a scalar constant
func (v *Variable) MulScalar(c float64) *Variable {
	return v.Mul(NewConstant(c))
}

// Mathematical Functions

// Sin implements sine function
func (v *Variable) Sin() *Variable {
	result := &Variable{
		value:    math.Sin(v.value),
		gradient: 0.0,
		children: []*Variable{v},
		name:     "sin",
	}

	result.backward = func() {
		v.gradient += math.Cos(v.value) * result.gradient // d(sin x)/dx = cos x
	}

	return result
}

// Cos implements cosine function
func (v *Variable) Cos() *Variable {
	result := &Variable{
		value:    math.Cos(v.value),
		gradient: 0.0,
		children: []*Variable{v},
		name:     "cos",
	}

	result.backward = func() {
		v.gradient += -math.Sin(v.value) * result.gradient // d(cos x)/dx = -sin x
	}

	return result
}

// Exp implements exponential function
func (v *Variable) Exp() *Variable {
	expVal := math.Exp(v.value)
	result := &Variable{
		value:    expVal,
		gradient: 0.0,
		children: []*Variable{v},
		name:     "exp",
	}

	result.backward = func() {
		v.gradient += expVal * result.gradient // d(e^x)/dx = e^x
	}

	return result
}

// Log implements natural logarithm
func (v *Variable) Log() *Variable {
	if v.value <= 0 {
		panic("logarithm of non-positive number")
	}

	result := &Variable{
		value:    math.Log(v.value),
		gradient: 0.0,
		children: []*Variable{v},
		name:     "log",
	}

	result.backward = func() {
		v.gradient += result.gradient / v.value // d(ln x)/dx = 1/x
	}

	return result
}

// Sqrt implements square root
func (v *Variable) Sqrt() *Variable {
	if v.value < 0 {
		panic("square root of negative number")
	}
	if v.value == 0 {
		panic("square root derivative undefined at zero")
	}

	sqrtVal := math.Sqrt(v.value)
	result := &Variable{
		value:    sqrtVal,
		gradient: 0.0,
		children: []*Variable{v},
		name:     "sqrt",
	}

	result.backward = func() {
		v.gradient += result.gradient / (2 * sqrtVal) // d(√x)/dx = 1/(2√x)
	}

	return result
}

// Tanh implements hyperbolic tangent
func (v *Variable) Tanh() *Variable {
	tanhVal := math.Tanh(v.value)
	result := &Variable{
		value:    tanhVal,
		gradient: 0.0,
		children: []*Variable{v},
		name:     "tanh",
	}

	result.backward = func() {
		v.gradient += (1 - tanhVal*tanhVal) * result.gradient // d(tanh x)/dx = 1 - tanh²x
	}

	return result
}

// Sigmoid implements sigmoid function
func (v *Variable) Sigmoid() *Variable {
	sigmoidVal := 1.0 / (1.0 + math.Exp(-v.value))
	result := &Variable{
		value:    sigmoidVal,
		gradient: 0.0,
		children: []*Variable{v},
		name:     "sigmoid",
	}

	result.backward = func() {
		v.gradient += sigmoidVal * (1 - sigmoidVal) * result.gradient // d(σ(x))/dx = σ(x)(1-σ(x))
	}

	return result
}

// ReLU implements ReLU activation
func (v *Variable) ReLU() *Variable {
	result := &Variable{
		value:    math.Max(0, v.value),
		gradient: 0.0,
		children: []*Variable{v},
		name:     "relu",
	}

	result.backward = func() {
		if v.value > 0 {
			v.gradient += result.gradient // d(ReLU(x))/dx = 1 if x > 0
		}
		// else gradient contribution is 0
	}

	return result
}

// LeakyReLU implements Leaky ReLU activation
func (v *Variable) LeakyReLU(alpha float64) *Variable {
	var resultVal float64
	if v.value > 0 {
		resultVal = v.value
	} else {
		resultVal = alpha * v.value
	}

	result := &Variable{
		value:    resultVal,
		gradient: 0.0,
		children: []*Variable{v},
		name:     "leaky_relu",
	}

	result.backward = func() {
		if v.value > 0 {
			v.gradient += result.gradient
		} else {
			v.gradient += alpha * result.gradient
		}
	}

	return result
}

// Helper functions

// Square computes x²
func (v *Variable) Square() *Variable {
	return v.Pow(2)
}

// Cube computes x³
func (v *Variable) Cube() *Variable {
	return v.Pow(3)
}

// Neg computes -x
func (v *Variable) Neg() *Variable {
	return v.MulScalar(-1)
}

// Loss Functions

// MSELoss computes mean squared error loss
func MSELoss(predicted, target []*Variable) *Variable {
	if len(predicted) != len(target) {
		panic("predicted and target must have same length")
	}

	loss := NewConstant(0)
	n := float64(len(predicted))

	for i := 0; i < len(predicted); i++ {
		diff := predicted[i].Sub(target[i])
		squared := diff.Square()
		loss = loss.Add(squared)
	}

	return loss.Div(NewConstant(n))
}

// BinaryCrossEntropyLoss computes binary cross-entropy loss
func BinaryCrossEntropyLoss(predicted, target *Variable) *Variable {
	// BCE = -(y*log(p) + (1-y)*log(1-p))
	epsilon := 1e-15

	// Clamp predicted to avoid log(0)
	predClamped := &Variable{
		value:    math.Max(epsilon, math.Min(1-epsilon, predicted.value)),
		gradient: 0.0,
		children: []*Variable{predicted},
		name:     "clamp",
	}

	predClamped.backward = func() {
		if predicted.value > epsilon && predicted.value < 1-epsilon {
			predicted.gradient += predClamped.gradient
		}
	}

	term1 := target.Mul(predClamped.Log())
	oneMinusTarget := NewConstant(1).Sub(target)
	oneMinusPred := NewConstant(1).Sub(predClamped)
	term2 := oneMinusTarget.Mul(oneMinusPred.Log())

	return term1.Add(term2).Neg()
}

// Neural Network Components

// LinearLayer represents a linear transformation: y = Wx + b
type LinearLayer struct {
	weights []*Variable // weight matrix (flattened)
	bias    []*Variable // bias vector
	inSize  int
	outSize int
}

// NewLinearLayer creates a new linear layer
func NewLinearLayer(inSize, outSize int) *LinearLayer {
	// Xavier initialization
	scale := math.Sqrt(2.0 / float64(inSize))

	weights := make([]*Variable, inSize*outSize)
	for i := 0; i < len(weights); i++ {
		weights[i] = NewVariable((rand.Float64()-0.5)*2*scale, fmt.Sprintf("w_%d", i))
	}

	bias := make([]*Variable, outSize)
	for i := 0; i < outSize; i++ {
		bias[i] = NewVariable(0.0, fmt.Sprintf("b_%d", i))
	}

	return &LinearLayer{
		weights: weights,
		bias:    bias,
		inSize:  inSize,
		outSize: outSize,
	}
}

// Forward performs forward pass
func (l *LinearLayer) Forward(input []*Variable) []*Variable {
	if len(input) != l.inSize {
		panic(fmt.Sprintf("input size mismatch: expected %d, got %d", l.inSize, len(input)))
	}

	output := make([]*Variable, l.outSize)

	for i := 0; i < l.outSize; i++ {
		sum := NewConstant(0)

		// Compute weighted sum
		for j := 0; j < l.inSize; j++ {
			weight := l.weights[i*l.inSize+j]
			term := input[j].Mul(weight)
			sum = sum.Add(term)
		}

		// Add bias
		output[i] = sum.Add(l.bias[i])
	}

	return output
}

// Parameters returns all trainable parameters
func (l *LinearLayer) Parameters() []*Variable {
	params := make([]*Variable, len(l.weights)+len(l.bias))
	copy(params, l.weights)
	copy(params[len(l.weights):], l.bias)
	return params
}

// SGD Optimizer
type SGD struct {
	lr float64
}

// NewSGD creates a new SGD optimizer
func NewSGD(lr float64) *SGD {
	return &SGD{lr: lr}
}

// Step performs one optimization step
func (sgd *SGD) Step(parameters []*Variable) {
	for _, param := range parameters {
		param.value -= sgd.lr * param.gradient
	}
}

// ZeroGrad clears gradients for all parameters
func (sgd *SGD) ZeroGrad(parameters []*Variable) {
	for _, param := range parameters {
		param.gradient = 0.0
	}
}

// Example functions and demonstrations

func main() {
	fmt.Println("Reverse-Mode Automatic Differentiation (Backpropagation)")
	fmt.Println("=========================================================\n")

	// Example 1: Basic gradient computation
	fmt.Println("1. Basic Gradient Computation:")
	x := NewVariable(2.0, "x")
	y := NewVariable(3.0, "y")

	// f = x² + 2xy + y²
	f := x.Square().Add(x.Mul(y).MulScalar(2)).Add(y.Square())
	f.name = "f"

	fmt.Printf("f = x² + 2xy + y² where x=%.1f, y=%.1f\n", x.Value(), y.Value())
	fmt.Printf("f = %.1f\n", f.Value())

	f.Backward()
	fmt.Printf("∂f/∂x = %.1f (expected: 2x + 2y = %.1f)\n", x.Grad(), 2*x.Value()+2*y.Value())
	fmt.Printf("∂f/∂y = %.1f (expected: 2x + 2y = %.1f)\n", y.Grad(), 2*x.Value()+2*y.Value())
	fmt.Println()

	// Example 2: Neural network forward and backward pass
	fmt.Println("2. Simple Neural Network:")

	// Reset gradients
	x.ZeroGrad()

	// Create a simple 1-layer network
	layer := NewLinearLayer(1, 1)

	// Forward pass: y = W*x + b -> sigmoid
	input := []*Variable{NewVariable(1.5, "input")}
	linear_out := layer.Forward(input)
	output := linear_out[0].Sigmoid()

	fmt.Printf("Input: %.2f\n", input[0].Value())
	fmt.Printf("Weight: %.4f, Bias: %.4f\n", layer.weights[0].Value(), layer.bias[0].Value())
	fmt.Printf("Linear output: %.4f\n", linear_out[0].Value())
	fmt.Printf("Final output: %.4f\n", output.Value())

	// Backward pass
	output.Backward()

	fmt.Printf("Gradient w.r.t. weight: %.4f\n", layer.weights[0].Grad())
	fmt.Printf("Gradient w.r.t. bias: %.4f\n", layer.bias[0].Grad())
	fmt.Printf("Gradient w.r.t. input: %.4f\n", input[0].Grad())
	fmt.Println()

	// Example 3: Training a simple model
	fmt.Println("3. Training Example (XOR approximation):")

	// Create network: 2 -> 3 -> 1
	layer1 := NewLinearLayer(2, 3)
	layer2 := NewLinearLayer(3, 1)
	optimizer := NewSGD(0.1)

	// Training data (XOR)
	trainX := [][]*Variable{
		{NewVariable(0, "x1"), NewVariable(0, "x2")},
		{NewVariable(0, "x1"), NewVariable(1, "x2")},
		{NewVariable(1, "x1"), NewVariable(0, "x2")},
		{NewVariable(1, "x1"), NewVariable(1, "x2")},
	}
	trainY := []*Variable{
		NewVariable(0, "y"),
		NewVariable(1, "y"),
		NewVariable(1, "y"),
		NewVariable(0, "y"),
	}

	// Get all parameters
	allParams := append(layer1.Parameters(), layer2.Parameters()...)

	// Training loop
	epochs := 1000
	for epoch := 0; epoch < epochs; epoch++ {
		totalLoss := NewConstant(0)

		for i := 0; i < len(trainX); i++ {
			// Forward pass
			h1 := layer1.Forward(trainX[i])
			// Apply activation
			for j := range h1 {
				h1[j] = h1[j].Tanh()
			}
			h2 := layer2.Forward(h1)
			pred := h2[0].Sigmoid()

			// Compute loss
			loss := BinaryCrossEntropyLoss(pred, trainY[i])
			totalLoss = totalLoss.Add(loss)
		}

		// Average loss
		avgLoss := totalLoss.Div(NewConstant(float64(len(trainX))))

		// Backward pass
		optimizer.ZeroGrad(allParams)
		avgLoss.Backward()

		// Update parameters
		optimizer.Step(allParams)

		if epoch%200 == 0 || epoch == epochs-1 {
			fmt.Printf("Epoch %4d: Loss = %.6f\n", epoch, avgLoss.Value())
		}
	}

	// Test the trained model
	fmt.Println("\nTrained model predictions:")
	fmt.Println("Input\t\tTarget\t\tPrediction")
	fmt.Println("--------------------------------")

	for i := 0; i < len(trainX); i++ {
		h1 := layer1.Forward(trainX[i])
		for j := range h1 {
			h1[j] = h1[j].Tanh()
		}
		h2 := layer2.Forward(h1)
		pred := h2[0].Sigmoid()

		fmt.Printf("[%.0f, %.0f]\t\t%.0f\t\t%.4f\n",
			trainX[i][0].Value(), trainX[i][1].Value(),
			trainY[i].Value(), pred.Value())
	}
}
