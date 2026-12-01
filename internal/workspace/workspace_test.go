package workspace

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func setup(t *testing.T) *Workspace {
	t.Helper()
	root := t.TempDir()
	os.MkdirAll(filepath.Join(root, "pkg", "sub"), 0o755)
	os.MkdirAll(filepath.Join(root, "node_modules", "x"), 0o755)
	os.WriteFile(filepath.Join(root, "pkg", "a.go"), []byte("package pkg\n\nfunc Hello() string { return \"hi\" }\n"), 0o644)
	os.WriteFile(filepath.Join(root, "pkg", "sub", "b.txt"), []byte("one\ntwo\nthree\n"), 0o644)
	os.WriteFile(filepath.Join(root, "node_modules", "x", "c.go"), []byte("func Hello()"), 0o644)
	ws, err := New(root, []string{"go test", "echo"})
	if err != nil {
		t.Fatal(err)
	}
	return ws
}

func TestPathEscape(t *testing.T) {
	ws := setup(t)
	outside := t.TempDir()
	os.WriteFile(filepath.Join(outside, "secret"), []byte("s"), 0o644)
	os.Symlink(outside, filepath.Join(ws.Root, "link"))

	for _, p := range []string{"link/secret", filepath.Join(outside, "secret")} {
		if _, err := ws.ReadFile(p, 0, 0); err == nil || !strings.Contains(err.Error(), "outside") {
			t.Errorf("ReadFile(%q) err = %v, want outside-workspace error", p, err)
		}
	}
	// "../" is clamped to the root rather than escaping it.
	if _, err := ws.WriteFile("../../escape.txt", "x"); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(ws.Root, "escape.txt")); err != nil {
		t.Errorf("clamped write not inside root: %v", err)
	}
	if _, err := ws.WriteFile("link/new", "x"); err == nil {
		t.Error("write through symlink to outside should fail")
	}
}

func TestReadFilePaging(t *testing.T) {
	ws := setup(t)
	out, err := ws.ReadFile("pkg/sub/b.txt", 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(out, "2\ttwo\n") || !strings.Contains(out, "offset=3") {
		t.Errorf("unexpected page: %q", out)
	}
	read, _, _ := ws.Activity()
	if len(read) != 1 || read[0] != "pkg/sub/b.txt" {
		t.Errorf("read activity = %v", read)
	}
}

func TestListAndGrepSkipDependencies(t *testing.T) {
	ws := setup(t)
	list, _ := ws.ListDir(".", true)
	if !strings.Contains(list, "pkg/sub/b.txt") || strings.Contains(list, "node_modules/x") {
		t.Errorf("list = %q", list)
	}
	g, err := ws.Grep(`func Hello`, "", "*.go")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(g, "pkg/a.go:3:") || strings.Contains(g, "node_modules") {
		t.Errorf("grep = %q", g)
	}
	if _, err := ws.Grep("(", "", ""); err == nil {
		t.Error("bad regexp should fail")
	}
}

func TestRunCommand(t *testing.T) {
	ws := setup(t)
	ctx := context.Background()
	out, err := ws.RunCommand(ctx, "echo hello")
	if err != nil || !strings.Contains(out, "exit code 0") || !strings.Contains(out, "hello") {
		t.Errorf("echo: %q %v", out, err)
	}
	for _, bad := range []string{"rm -rf /", "go build", "echo hi; rm x", "echo $(id)", "echo a && echo b"} {
		if _, err := ws.RunCommand(ctx, bad); err == nil {
			t.Errorf("%q should be rejected", bad)
		}
	}
	_, _, cmds := ws.Activity()
	if len(cmds) != 1 || cmds[0] != "echo hello" {
		t.Errorf("commands = %v", cmds)
	}
}

func TestFileClaims(t *testing.T) {
	root := t.TempDir()
	claims := NewFileClaims()
	a, _ := New(root, nil)
	b, _ := New(root, nil)
	a.Claims, b.Claims = claims, claims

	if _, err := a.WriteFile("pkg/x_test.go", "a1"); err != nil {
		t.Fatal(err)
	}
	if _, err := a.WriteFile("pkg/x_test.go", "a2"); err != nil {
		t.Errorf("owner rewriting its own file: %v", err)
	}
	if _, err := b.WriteFile("pkg/x_test.go", "b"); err == nil || !strings.Contains(err.Error(), "another local agent") {
		t.Errorf("second agent writing a claimed file: err = %v", err)
	}
	if _, err := b.WriteFile("pkg/y_test.go", "b"); err != nil {
		t.Errorf("second agent writing its own file: %v", err)
	}
	if data, _ := os.ReadFile(filepath.Join(root, "pkg", "x_test.go")); string(data) != "a2" {
		t.Errorf("claimed file content = %q", data)
	}
	if _, written, _ := b.Activity(); len(written) != 1 || written[0] != "pkg/y_test.go" {
		t.Errorf("rejected write recorded: %v", written)
	}

	a.Close()
	if _, err := b.WriteFile("pkg/x_test.go", "b"); err != nil {
		t.Errorf("write after owner closed: %v", err)
	}
}
