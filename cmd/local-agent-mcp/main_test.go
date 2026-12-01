package main

import (
	"reflect"
	"testing"
)

func TestThinkingTools(t *testing.T) {
	all := map[string]bool{"delegate_task": true, "summarize": true, "search_code": true, "generate_tests": true}
	tests := map[string]map[string]bool{
		"true":                    all,
		"false":                   {},
		"summarize":               {"summarize": true},
		" summarize, search_code": {"summarize": true, "search_code": true},
	}
	for in, want := range tests {
		if got := thinkingTools(in); !reflect.DeepEqual(got, want) {
			t.Errorf("thinkingTools(%q) = %v, want %v", in, got, want)
		}
	}
}
