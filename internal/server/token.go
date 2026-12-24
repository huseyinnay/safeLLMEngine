package server

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

const minTokenLength = 16

// LoadTokenFile reads an API bearer token from a strictly owner-only (0600 or 0400) file.
// Rejects symlinks to insecure files, group/world-readable files, and short/weak tokens.
func LoadTokenFile(path string) (string, error) {
	if strings.TrimSpace(path) == "" {
		return "", errors.New("server: token file path cannot be empty")
	}

	resolved, err := filepath.EvalSymlinks(path)
	if err != nil {
		return "", fmt.Errorf("server: cannot resolve token file %q: %w", path, err)
	}
	st, err := os.Stat(resolved)
	if err != nil {
		return "", fmt.Errorf("server: cannot stat token file %q: %w", path, err)
	}
	if !st.Mode().IsRegular() {
		return "", fmt.Errorf("server: token file %q must be a regular file", path)
	}
	// Reject any group or world permissions (must be 0600, 0400, etc.)
	if st.Mode().Perm()&0o077 != 0 {
		return "", fmt.Errorf("server: insecure permissions %#o on token file %q (must be 0600 or 0400)", st.Mode().Perm(), path)
	}
	if st.Size() > 4096 {
		return "", fmt.Errorf("server: token file %q unexpectedly large (%d bytes)", path, st.Size())
	}

	raw, err := os.ReadFile(resolved)
	if err != nil {
		return "", fmt.Errorf("server: failed reading token file: %w", err)
	}
	defer wipeBytes(raw)

	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) < minTokenLength {
		return "", fmt.Errorf("server: token in %q is too short (%d chars; minimum %d, recommend `openssl rand -hex 32`)", path, len(trimmed), minTokenLength)
	}
	if bytes.ContainsAny(trimmed, "\r\n") {
		return "", fmt.Errorf("server: token in %q must be a single line", path)
	}

	return string(trimmed), nil
}
