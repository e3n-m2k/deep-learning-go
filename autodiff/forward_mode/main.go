package main

import (
	"fmt"
	"math"
)

// Dual represents a dual number for automatic differentiation
// val is the function value, grad is the derivative
type Dual struct {
	val  float64
	grad float64
}

// NewDual creates a new dual number
func NewDual(value, gradient float64) Dual {
	return Dual{val: value, grad: gradient}
}

// NewVariable creates a variable for differentiation (gradient = 1)
func NewVariable(value float64) Dual {
	return Dual{val: value, grad: 1.0}
}

// NewConstant creates a constant (gradient = 0)
func NewConstant(value float64) Dual {
	return Dual{val: value, grad: 0.0}
}

// Value returns the function value
func (d Dual) Value() float64 {
	return d.val
}

// Gradient returns the derivative
func (d Dual) Gradient() float64 {
	return d.grad
}

// String provides a string representation
func (d Dual) String() string {
	return fmt.Sprintf("Dual{val: %.4f, grad: %.4f}", d.val, d.grad)
}

// Arithmetic Operations

// Add implements addition: (f + g)' = f' + g'
func (d Dual) Add(other Dual) Dual {
	return Dual{
		val:  d.val + other.val,
		grad: d.grad + other.grad,
	}
}

// Sub implements subtraction: (f - g)' = f' - g'
func (d Dual) Sub(other Dual) Dual {
	return Dual{
		val:  d.val - other.val,
		grad: d.grad - other.grad,
	}
}

// Mul implements multiplication: (f * g)' = f' * g + f * g'
func (d Dual) Mul(other Dual) Dual {
	return Dual{
		val:  d.val * other.val,
		grad: d.grad*other.val + d.val*other.grad,
	}
}

// Div implements division: (f / g)' = (f' * g - f * g') / g²
func (d Dual) Div(other Dual) Dual {
	if math.Abs(other.val) < 1e-15 {
		panic("division by zero in dual number")
	}
	return Dual{
		val:  d.val / other.val,
		grad: (d.grad*other.val - d.val*other.grad) / (other.val * other.val),
	}
}

// Pow implements power: (f^n)' = n * f^(n-1) * f'
func (d Dual) Pow(n float64) Dual {
	if d.val < 0 && n != math.Floor(n) {
		panic("negative base with non-integer exponent")
	}
	return Dual{
		val:  math.Pow(d.val, n),
		grad: n * math.Pow(d.val, n-1) * d.grad,
	}
}

// Convenience methods for scalar operations

// AddScalar adds a scalar constant
func (d Dual) AddScalar(c float64) Dual {
	return d.Add(NewConstant(c))
}

// MulScalar multiplies by a scalar constant
func (d Dual) MulScalar(c float64) Dual {
	return d.Mul(NewConstant(c))
}

// Mathematical Functions

// Sin implements sine: (sin f)' = cos f * f'
func (d Dual) Sin() Dual {
	return Dual{
		val:  math.Sin(d.val),
		grad: math.Cos(d.val) * d.grad,
	}
}

// Cos implements cosine: (cos f)' = -sin f * f'
func (d Dual) Cos() Dual {
	return Dual{
		val:  math.Cos(d.val),
		grad: -math.Sin(d.val) * d.grad,
	}
}

// Exp implements exponential: (e^f)' = e^f * f'
func (d Dual) Exp() Dual {
	expVal := math.Exp(d.val)
	return Dual{
		val:  expVal,
		grad: expVal * d.grad,
	}
}

// Log implements natural logarithm: (ln f)' = f'/f
func (d Dual) Log() Dual {
	if d.val <= 0 {
		panic("logarithm of non-positive number")
	}
	return Dual{
		val:  math.Log(d.val),
		grad: d.grad / d.val,
	}
}

// Sqrt implements square root: (√f)' = f'/(2√f)
func (d Dual) Sqrt() Dual {
	if d.val < 0 {
		panic("square root of negative number")
	}
	if d.val == 0 {
		panic("square root derivative undefined at zero")
	}
	sqrtVal := math.Sqrt(d.val)
	return Dual{
		val:  sqrtVal,
		grad: d.grad / (2 * sqrtVal),
	}
}

// Tanh implements hyperbolic tangent: (tanh f)' = sech²f * f' = (1 - tanh²f) * f'
func (d Dual) Tanh() Dual {
	tanhVal := math.Tanh(d.val)
	return Dual{
		val:  tanhVal,
		grad: (1 - tanhVal*tanhVal) * d.grad,
	}
}

// Sigmoid implements sigmoid function: σ(f)' = σ(f) * (1 - σ(f)) * f'
func (d Dual) Sigmoid() Dual {
	sigmoidVal := 1.0 / (1.0 + math.Exp(-d.val))
	return Dual{
		val:  sigmoidVal,
		grad: sigmoidVal * (1 - sigmoidVal) * d.grad,
	}
}

// ReLU implements ReLU: ReLU(f)' = f' if f > 0, else 0
func (d Dual) ReLU() Dual {
	if d.val > 0 {
		return Dual{val: d.val, grad: d.grad}
	}
	return Dual{val: 0, grad: 0}
}

// Helper functions for common patterns

// Square computes x²
func (d Dual) Square() Dual {
	return d.Pow(2)
}

// Cube computes x³
func (d Dual) Cube() Dual {
	return d.Pow(3)
}

// Abs computes absolute value: |f|' = sign(f) * f'
func (d Dual) Abs() Dual {
	if d.val > 0 {
		return Dual{val: d.val, grad: d.grad}
	} else if d.val < 0 {
		return Dual{val: -d.val, grad: -d.grad}
	} else {
		// Derivative is undefined at 0, but we'll return 0
		return Dual{val: 0, grad: 0}
	}
}

// Differentiate computes the derivative of a function at a point
func Differentiate(f func(Dual) Dual, x float64) float64 {
	dualX := NewVariable(x)
	result := f(dualX)
	return result.Gradient()
}

// EvaluateAndDifferentiate computes both function value and derivative
func EvaluateAndDifferentiate(f func(Dual) Dual, x float64) (float64, float64) {
	dualX := NewVariable(x)
	result := f(dualX)
	return result.Value(), result.Gradient()
}

// Example functions to demonstrate usage

// Polynomial: f(x) = 3x³ + 2x² - 5x + 1
func polynomial(x Dual) Dual {
	// f(x) = 3x³ + 2x² - 5x + 1
	term1 := NewConstant(3).Mul(x.Cube())
	term2 := NewConstant(2).Mul(x.Square())
	term3 := NewConstant(-5).Mul(x)
	term4 := NewConstant(1)

	return term1.Add(term2).Add(term3).Add(term4)
}

// Trigonometric function: f(x) = sin(x) * cos(x)
func trigFunction(x Dual) Dual {
	return x.Sin().Mul(x.Cos())
}

// Exponential function: f(x) = e^(x²)
func expFunction(x Dual) Dual {
	return x.Square().Exp()
}

// Complex function: f(x) = ln(1 + e^x) (log-sum-exp)
func logSumExp(x Dual) Dual {
	return NewConstant(1).Add(x.Exp()).Log()
}

// Neural network activation example: f(x) = tanh(2x + 1)
func neuralActivation(x Dual) Dual {
	return x.MulScalar(2).AddScalar(1).Tanh()
}

// Gradient descent example
func gradientDescent(f func(Dual) Dual, startX float64, learningRate float64, iterations int) float64 {
	x := startX
	fmt.Printf("Gradient Descent Optimization:\n")
	fmt.Printf("Initial x: %.6f\n", x)

	for i := 0; i < iterations; i++ {
		value, gradient := EvaluateAndDifferentiate(f, x)
		x = x - learningRate*gradient

		if i%10 == 0 || i == iterations-1 {
			fmt.Printf("Iteration %3d: x=%.6f, f(x)=%.6f, f'(x)=%.6f\n",
				i+1, x, value, gradient)
		}
	}

	return x
}

func main() {
	fmt.Println("Automatic Differentiation in Go")
	fmt.Println("===============================\n")

	// Example 1: Basic derivative computation
	fmt.Println("1. Basic Derivative Computation:")
	x := 2.0

	// f(x) = 3x³ + 2x² - 5x + 1
	// f'(x) = 9x² + 4x - 5
	expectedDerivative := 9*x*x + 4*x - 5
	computedDerivative := Differentiate(polynomial, x)

	fmt.Printf("f(x) = 3x³ + 2x² - 5x + 1 at x=%.1f\n", x)
	fmt.Printf("Expected f'(%.1f) = %.4f\n", x, expectedDerivative)
	fmt.Printf("Computed f'(%.1f) = %.4f\n", x, computedDerivative)
	fmt.Printf("Error: %.2e\n\n", math.Abs(expectedDerivative-computedDerivative))

	// Example 2: Trigonometric functions
	fmt.Println("2. Trigonometric Function:")
	x = math.Pi / 4

	value, derivative := EvaluateAndDifferentiate(trigFunction, x)
	// f(x) = sin(x)cos(x) = sin(2x)/2
	// f'(x) = cos(2x)
	expected := math.Cos(2 * x)

	fmt.Printf("f(x) = sin(x)cos(x) at x=π/4\n")
	fmt.Printf("f(π/4) = %.4f\n", value)
	fmt.Printf("Expected f'(π/4) = %.4f\n", expected)
	fmt.Printf("Computed f'(π/4) = %.4f\n", derivative)
	fmt.Printf("Error: %.2e\n\n", math.Abs(expected-derivative))

	// Example 3: Exponential function
	fmt.Println("3. Exponential Function:")
	x = 1.0

	value, derivative = EvaluateAndDifferentiate(expFunction, x)
	// f(x) = e^(x²), f'(x) = 2x * e^(x²)
	expected = 2 * x * math.Exp(x*x)

	fmt.Printf("f(x) = e^(x²) at x=%.1f\n", x)
	fmt.Printf("f(%.1f) = %.4f\n", x, value)
	fmt.Printf("Expected f'(%.1f) = %.4f\n", x, expected)
	fmt.Printf("Computed f'(%.1f) = %.4f\n", x, derivative)
	fmt.Printf("Error: %.2e\n\n", math.Abs(expected-derivative))

	// Example 4: Neural network activation
	fmt.Println("4. Neural Network Activation:")
	x = 0.5

	value, derivative = EvaluateAndDifferentiate(neuralActivation, x)
	fmt.Printf("f(x) = tanh(2x + 1) at x=%.1f\n", x)
	fmt.Printf("f(%.1f) = %.4f\n", x, value)
	fmt.Printf("f'(%.1f) = %.4f\n", x, derivative)
	fmt.Println()

	// Example 5: Multiple evaluations for plotting derivatives
	fmt.Println("5. Function and Derivative Values:")
	fmt.Println("x\t\tf(x)\t\tf'(x)")
	fmt.Println("----------------------------------------")

	for i := -20; i <= 20; i++ {
		x := float64(i) * 0.1
		value, derivative := EvaluateAndDifferentiate(logSumExp, x)
		fmt.Printf("%.1f\t\t%.4f\t\t%.4f\n", x, value, derivative)
	}
	fmt.Println()

	// Example 6: Gradient descent optimization
	fmt.Println("6. Gradient Descent Example:")
	// Minimize f(x) = (x-3)² + 2
	objectiveFunction := func(x Dual) Dual {
		return x.Sub(NewConstant(3)).Square().Add(NewConstant(2))
	}

	optimizedX := gradientDescent(objectiveFunction, 10.0, 0.1, 50)
	fmt.Printf("Final optimized x: %.6f (expected: 3.0)\n\n", optimizedX)

	// Example 7: Demonstrate dual number arithmetic
	fmt.Println("7. Dual Number Arithmetic:")
	a := NewDual(3.0, 1.0) // represents variable with value 3
	b := NewDual(2.0, 0.0) // represents constant 2

	fmt.Printf("a = %s\n", a)
	fmt.Printf("b = %s\n", b)
	fmt.Printf("a + b = %s\n", a.Add(b))
	fmt.Printf("a * b = %s\n", a.Mul(b))
	fmt.Printf("a / b = %s\n", a.Div(b))
	fmt.Printf("a² = %s\n", a.Square())
	fmt.Printf("sin(a) = %s\n", a.Sin())
	fmt.Printf("exp(a) = %s\n", a.Exp())
}
