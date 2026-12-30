package gguf

import (
	"os"
	"path/filepath"
	"testing"
)

func TestSplitShardHelpers(t *testing.T) {
	if IsSecondarySplitShard("qwen2.5-7b-instruct-q4_k_m.gguf") {
		t.Fatal("single-file GGUF should not be secondary shard")
	}
	if IsSecondarySplitShard("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf") {
		t.Fatal("shard 1 should not be secondary shard")
	}
	if !IsSecondarySplitShard("Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf") {
		t.Fatal("shard 2 must be identified as secondary shard")
	}

	dir := t.TempDir()
	s1 := filepath.Join(dir, "Demo-00001-of-00002.gguf")
	s2 := filepath.Join(dir, "Demo-00002-of-00002.gguf")
	_ = os.WriteFile(s1, make([]byte, 1000), 0o600)
	_ = os.WriteFile(s2, make([]byte, 500), 0o600)

	if got := TotalModelSizeBytes(s1, 1000); got != 1500 {
		t.Fatalf("expected total split size 1500, got %d", got)
	}
}
