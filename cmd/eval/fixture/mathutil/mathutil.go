// Package mathutil has small integer helpers.
package mathutil

// Clamp limits v to the range [lo, hi]. It panics if lo > hi.
func Clamp(v, lo, hi int) int {
	if lo > hi {
		panic("mathutil: lo > hi")
	}
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// GCD returns the greatest common divisor of a and b, always non-negative.
// GCD(0, 0) is 0.
func GCD(a, b int) int {
	if a < 0 {
		a = -a
	}
	if b < 0 {
		b = -b
	}
	for b != 0 {
		a, b = b, a%b
	}
	return a
}
