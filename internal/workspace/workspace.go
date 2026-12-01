// Package workspace gives the local agent sandboxed access to one directory
// tree: reading, listing, searching and writing files, and running
// allow-listed commands.
package workspace

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
)

// Limits keep tool output small enough for a local model's context.
const (
	maxReadLines   = 400
	maxListEntries = 300
	maxGrepMatches = 100
	maxGrepFile    = 1 << 20 // skip files larger than 1 MiB
	maxOutputBytes = 16 << 10
	commandTimeout = 3 * time.Minute
)

// skipDirs are never listed or searched.
var skipDirs = map[string]bool{
	".git": true, "node_modules": true, "vendor": true, ".venv": true,
	"__pycache__": true, "dist": true, "build": true, "target": true, "bin": true,
}

// Workspace is rooted at one directory. Paths given to its methods are
// relative to Root and may not escape it.
type Workspace struct {
	Root            string
	AllowedCommands [][]string // command prefixes, e.g. {"go","test"}
	// Claims, if set, is shared by workspaces of agents running at the same
	// time, so two of them cannot write the same file. Call Close when the
	// agent finishes to release its files.
	Claims *FileClaims

	mu       sync.Mutex
	read     map[string]bool
	written  map[string]bool
	commands []string
}

// New returns a workspace rooted at root (made absolute and symlink-resolved).
func New(root string, allowed []string) (*Workspace, error) {
	abs, err := filepath.Abs(root)
	if err != nil {
		return nil, err
	}
	abs, err = filepath.EvalSymlinks(abs)
	if err != nil {
		return nil, err
	}
	w := &Workspace{Root: abs}
	for _, a := range allowed {
		if f := strings.Fields(a); len(f) > 0 {
			w.AllowedCommands = append(w.AllowedCommands, f)
		}
	}
	w.Reset()
	return w, nil
}

// Reset clears the activity record.
func (w *Workspace) Reset() {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.read, w.written, w.commands = map[string]bool{}, map[string]bool{}, nil
}

// Activity reports which files were read and written and which commands ran
// since the last Reset.
func (w *Workspace) Activity() (read, written, commands []string) {
	w.mu.Lock()
	defer w.mu.Unlock()
	return sortedKeys(w.read), sortedKeys(w.written), append([]string(nil), w.commands...)
}

func sortedKeys(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// resolve turns a workspace-relative path into an absolute one inside Root.
func (w *Workspace) resolve(rel string) (string, error) {
	if rel == "" {
		rel = "."
	}
	if filepath.IsAbs(rel) {
		// Accept absolute paths that already point inside the root.
		r, err := filepath.Rel(w.Root, rel)
		if err != nil || r == ".." || strings.HasPrefix(r, ".."+string(os.PathSeparator)) {
			return "", fmt.Errorf("path %q is outside the workspace", rel)
		}
		rel = r
	}
	abs := filepath.Join(w.Root, filepath.Clean("/"+rel))
	// Resolve symlinks on the longest existing prefix so links cannot escape.
	check := abs
	for {
		real, err := filepath.EvalSymlinks(check)
		if err == nil {
			if real != w.Root && !strings.HasPrefix(real, w.Root+string(os.PathSeparator)) {
				return "", fmt.Errorf("path %q is outside the workspace", rel)
			}
			break
		}
		parent := filepath.Dir(check)
		if parent == check {
			break
		}
		check = parent
	}
	return abs, nil
}

func (w *Workspace) relPath(abs string) string {
	r, err := filepath.Rel(w.Root, abs)
	if err != nil {
		return abs
	}
	return filepath.ToSlash(r)
}

// ReadFile returns lines [offset, offset+limit) of a file, numbered from 1.
func (w *Workspace) ReadFile(path string, offset, limit int) (string, error) {
	abs, err := w.resolve(path)
	if err != nil {
		return "", err
	}
	data, err := os.ReadFile(abs)
	if err != nil {
		return "", err
	}
	if bytes.IndexByte(data, 0) >= 0 {
		return "", fmt.Errorf("%s looks like a binary file", path)
	}
	w.mu.Lock()
	w.read[w.relPath(abs)] = true
	w.mu.Unlock()

	lines := strings.Split(string(data), "\n")
	if offset < 1 {
		offset = 1
	}
	if limit <= 0 || limit > maxReadLines {
		limit = maxReadLines
	}
	if offset > len(lines) {
		return fmt.Sprintf("(file has %d lines)", len(lines)), nil
	}
	end := min(offset-1+limit, len(lines))
	var b strings.Builder
	for i := offset - 1; i < end; i++ {
		fmt.Fprintf(&b, "%d\t%s\n", i+1, lines[i])
	}
	if end < len(lines) {
		fmt.Fprintf(&b, "... (%d more lines; call again with offset=%d)\n", len(lines)-end, end+1)
	}
	return b.String(), nil
}

// ListDir lists a directory, optionally recursively. Directories end in "/".
func (w *Workspace) ListDir(path string, recursive bool) (string, error) {
	abs, err := w.resolve(path)
	if err != nil {
		return "", err
	}
	var entries []string
	truncated := false
	walk := func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if p == abs {
			return nil
		}
		if d.IsDir() && skipDirs[d.Name()] {
			return filepath.SkipDir
		}
		if len(entries) >= maxListEntries {
			truncated = true
			return fs.SkipAll
		}
		name := w.relPath(p)
		if d.IsDir() {
			name += "/"
		}
		entries = append(entries, name)
		if d.IsDir() && !recursive {
			return filepath.SkipDir
		}
		return nil
	}
	if err := filepath.WalkDir(abs, walk); err != nil {
		return "", err
	}
	out := strings.Join(entries, "\n")
	if truncated {
		out += fmt.Sprintf("\n... (stopped at %d entries; list a subdirectory)", maxListEntries)
	}
	if out == "" {
		out = "(empty)"
	}
	return out, nil
}

// Grep searches files under path for a regular expression. glob, if set,
// filters file names (e.g. "*.go").
func (w *Workspace) Grep(pattern, path, glob string) (string, error) {
	re, err := regexp.Compile(pattern)
	if err != nil {
		return "", fmt.Errorf("invalid regular expression: %w", err)
	}
	abs, err := w.resolve(path)
	if err != nil {
		return "", err
	}
	var b strings.Builder
	matches := 0
	walk := func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			if p != abs && skipDirs[d.Name()] {
				return filepath.SkipDir
			}
			return nil
		}
		if glob != "" {
			if ok, _ := filepath.Match(glob, d.Name()); !ok {
				return nil
			}
		}
		if info, err := d.Info(); err != nil || info.Size() > maxGrepFile {
			return nil
		}
		data, err := os.ReadFile(p)
		if err != nil || bytes.IndexByte(data, 0) >= 0 {
			return nil
		}
		sc := bufio.NewScanner(bytes.NewReader(data))
		sc.Buffer(make([]byte, 64<<10), maxGrepFile)
		for n := 1; sc.Scan(); n++ {
			if re.MatchString(sc.Text()) {
				line := sc.Text()
				if len(line) > 200 {
					line = line[:200] + "…"
				}
				fmt.Fprintf(&b, "%s:%d: %s\n", w.relPath(p), n, line)
				if matches++; matches >= maxGrepMatches {
					return fs.SkipAll
				}
			}
		}
		return nil
	}
	if err := filepath.WalkDir(abs, walk); err != nil {
		return "", err
	}
	if matches == 0 {
		return "(no matches)", nil
	}
	if matches >= maxGrepMatches {
		fmt.Fprintf(&b, "... (stopped at %d matches; narrow the pattern or path)\n", maxGrepMatches)
	}
	return b.String(), nil
}

// WriteFile creates or overwrites a file, creating parent directories.
func (w *Workspace) WriteFile(path, content string) (string, error) {
	abs, err := w.resolve(path)
	if err != nil {
		return "", err
	}
	if abs == w.Root {
		return "", errors.New("path must name a file")
	}
	if w.Claims != nil {
		if err := w.Claims.claim(w.relPath(abs), w); err != nil {
			return "", err
		}
	}
	if err := os.MkdirAll(filepath.Dir(abs), 0o755); err != nil {
		return "", err
	}
	if err := os.WriteFile(abs, []byte(content), 0o644); err != nil {
		return "", err
	}
	w.mu.Lock()
	w.written[w.relPath(abs)] = true
	w.mu.Unlock()
	return fmt.Sprintf("wrote %d bytes to %s", len(content), w.relPath(abs)), nil
}

// Close releases the files this workspace claimed.
func (w *Workspace) Close() {
	if w.Claims != nil {
		w.Claims.releaseAll(w)
	}
}

// FileClaims records which running agent owns each written file, so agents
// working in parallel cannot overwrite each other's files.
type FileClaims struct {
	mu    sync.Mutex
	owner map[string]*Workspace
}

// NewFileClaims returns an empty claim table.
func NewFileClaims() *FileClaims {
	return &FileClaims{owner: map[string]*Workspace{}}
}

func (c *FileClaims) claim(path string, w *Workspace) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if o, ok := c.owner[path]; ok && o != w {
		return fmt.Errorf("%s is being written by another local agent running in parallel; write a different file", path)
	}
	c.owner[path] = w
	return nil
}

func (c *FileClaims) releaseAll(w *Workspace) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for p, o := range c.owner {
		if o == w {
			delete(c.owner, p)
		}
	}
}

// RunCommand runs an allow-listed command in the workspace root without a
// shell. It returns the exit status and combined output.
func (w *Workspace) RunCommand(ctx context.Context, command string) (string, error) {
	if strings.ContainsAny(command, "|&;<>`$(){}\\\n") {
		return "", errors.New("shell syntax is not allowed; give a single plain command")
	}
	args := strings.Fields(command)
	if len(args) == 0 {
		return "", errors.New("empty command")
	}
	if !w.allowed(args) {
		return "", fmt.Errorf("command not allowed: %q. Allowed prefixes: %s", command, w.allowedList())
	}
	w.mu.Lock()
	w.commands = append(w.commands, command)
	w.mu.Unlock()

	ctx, cancel := context.WithTimeout(ctx, commandTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, args[0], args[1:]...)
	cmd.Dir = w.Root
	out, err := cmd.CombinedOutput()
	status := "exit code 0"
	if err != nil {
		var ee *exec.ExitError
		switch {
		case ctx.Err() != nil:
			status = "timed out after " + commandTimeout.String()
		case errors.As(err, &ee):
			status = fmt.Sprintf("exit code %d", ee.ExitCode())
		default:
			return "", err
		}
	}
	text := string(out)
	if len(text) > maxOutputBytes {
		text = "... (output truncated, showing the end)\n" + text[len(text)-maxOutputBytes:]
	}
	return status + "\n" + text, nil
}

func (w *Workspace) allowed(args []string) bool {
	for _, prefix := range w.AllowedCommands {
		if len(args) < len(prefix) {
			continue
		}
		ok := true
		for i, p := range prefix {
			if args[i] != p {
				ok = false
				break
			}
		}
		if ok {
			return true
		}
	}
	return false
}

func (w *Workspace) allowedList() string {
	if len(w.AllowedCommands) == 0 {
		return "(none)"
	}
	var s []string
	for _, p := range w.AllowedCommands {
		s = append(s, strings.Join(p, " "))
	}
	return strings.Join(s, ", ")
}
