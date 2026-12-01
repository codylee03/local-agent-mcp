package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestTasksAreValid(t *testing.T) {
	var tasks []Task
	if err := json.Unmarshal(tasksJSON, &tasks); err != nil {
		t.Fatal(err)
	}
	seen := map[string]bool{}
	for _, tk := range tasks {
		if seen[tk.ID] {
			t.Errorf("duplicate id %s", tk.ID)
		}
		seen[tk.ID] = true
		if r := grade(tk.Check, ""); len(r) > 0 && strings.HasPrefix(r[0], "bad pattern") {
			t.Errorf("%s: %v", tk.ID, r)
		}
	}
}

func TestGrade(t *testing.T) {
	c := Check{All: []string{`status\.go`}, Any: []string{"418", "teapot"}, None: []string{"^nope$"}}
	if r := grade(c, "See STATUS.GO line 54: 418"); len(r) != 0 {
		t.Errorf("unexpected failures: %v", r)
	}
	if r := grade(c, "nope\nstatus.go"); len(r) != 2 {
		t.Errorf("want 2 failures (any + none), got %v", r)
	}
}

func TestGradeTestsCatchesSourceEdits(t *testing.T) {
	root := t.TempDir()
	if err := makeCorpus("fixture", root); err != nil {
		t.Fatal(err)
	}
	before := hashNonTestFiles(root)
	src := filepath.Join(root, "mathutil", "mathutil.go")
	data, _ := os.ReadFile(src)
	os.WriteFile(src, append(data, []byte("\n// edited\n")...), 0o644)
	os.WriteFile(filepath.Join(root, "mathutil", "m_test.go"), []byte("package mathutil\n\nimport \"testing\"\n\nfunc TestOK(t *testing.T) {}\n"), 0o644)

	r := gradeTests(root, "go test ./mathutil", before, []string{"mathutil/m_test.go"})
	if len(r) != 1 || !strings.Contains(r[0], "modified non-test file") {
		t.Errorf("reasons = %v", r)
	}
}
