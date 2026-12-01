package server

import "testing"

func TestParseConfidence(t *testing.T) {
	tests := []struct {
		in, answer, level, note string
	}{
		{"answer\nCONFIDENCE: high - checked it", "answer", "high", "checked it"},
		{"answer\n\n**Confidence:** Medium — partly guessed\n", "answer", "medium", "partly guessed"},
		{"answer\nconfidence: low", "answer", "low", ""},
		{"no rating here", "no rating here", "unknown", ""},
		{"CONFIDENCE: low - draft\nmore\nCONFIDENCE: high - final", "CONFIDENCE: low - draft\nmore", "high", "final"},
		{"my confidence: high in this", "my confidence: high in this", "unknown", ""},
	}
	for _, tt := range tests {
		a, l, n := parseConfidence(tt.in)
		if a != tt.answer || l != tt.level || n != tt.note {
			t.Errorf("parseConfidence(%q) = %q, %q, %q; want %q, %q, %q", tt.in, a, l, n, tt.answer, tt.level, tt.note)
		}
	}
}
