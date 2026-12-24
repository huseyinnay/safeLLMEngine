package server

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadTokenFile(t *testing.T) {
	dir := t.TempDir()

	// 1. Valid 0600 high-entropy token file
	goodPath := filepath.Join(dir, "good.token")
	goodToken := "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
	if err := os.WriteFile(goodPath, []byte(goodToken+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(goodPath, 0o600); err != nil {
		t.Fatal(err)
	}
	got, err := LoadTokenFile(goodPath)
	if err != nil {
		t.Fatalf("LoadTokenFile(good) failed: %v", err)
	}
	if got != goodToken {
		t.Fatalf("got %q, want %q", got, goodToken)
	}

	// 2. Reject group/world-readable file (0644)
	loosePath := filepath.Join(dir, "loose.token")
	if err := os.WriteFile(loosePath, []byte(goodToken), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(loosePath, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadTokenFile(loosePath); err == nil || !strings.Contains(err.Error(), "insecure permissions") {
		t.Fatalf("expected insecure permissions error, got: %v", err)
	}

	// 3. Reject weak short token
	weakPath := filepath.Join(dir, "weak.token")
	if err := os.WriteFile(weakPath, []byte("123456"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(weakPath, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadTokenFile(weakPath); err == nil || !strings.Contains(err.Error(), "too short") {
		t.Fatalf("expected too short error, got: %v", err)
	}
}
