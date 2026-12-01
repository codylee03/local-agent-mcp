// Package durationfmt formats durations for people.
package durationfmt

import (
	"fmt"
	"strings"
	"time"
)

// Human formats d like "1h 2m 3s", dropping zero units. Durations under one
// second are "0s"; negative durations get a leading "-".
func Human(d time.Duration) string {
	if d < 0 {
		return "-" + Human(-d)
	}
	d = d.Truncate(time.Second)
	if d == 0 {
		return "0s"
	}
	h := d / time.Hour
	d -= h * time.Hour
	m := d / time.Minute
	d -= m * time.Minute
	s := d / time.Second

	var parts []string
	if h > 0 {
		parts = append(parts, fmt.Sprintf("%dh", h))
	}
	if m > 0 {
		parts = append(parts, fmt.Sprintf("%dm", m))
	}
	if s > 0 {
		parts = append(parts, fmt.Sprintf("%ds", s))
	}
	return strings.Join(parts, " ")
}
