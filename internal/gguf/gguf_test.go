package gguf

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func buildSyntheticGGUFv3(t *testing.T) []byte {
	t.Helper()
	var buf bytes.Buffer

	// Magic + Version 3 + TensorCount (291) + MetadataKVCount (5)
	buf.WriteString("GGUF")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(3))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(291))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(5))

	writeKVString := func(k, v string) {
		writeGGUFString(&buf, k)
		_ = binary.Write(&buf, binary.LittleEndian, uint32(TypeString))
		writeGGUFString(&buf, v)
	}
	writeKVUint32 := func(k string, v uint32) {
		writeGGUFString(&buf, k)
		_ = binary.Write(&buf, binary.LittleEndian, uint32(TypeUint32))
		_ = binary.Write(&buf, binary.LittleEndian, v)
	}

	// 1. general.architecture
	writeKVString("general.architecture", "llama")
	// 2. general.name
	writeKVString("general.name", "Llama-3-8B-Instruct-Q4_K_M")
	// 3. llama.context_length
	writeKVUint32("llama.context_length", 8192)
	// 4. tokenizer.ggml.tokens (string array)
	writeGGUFString(&buf, "tokenizer.ggml.tokens")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(TypeArray))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(TypeString))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(3))
	writeGGUFString(&buf, "<bos>")
	writeGGUFString(&buf, "merhaba")
	writeGGUFString(&buf, "<eos>")
	// 5. tokenizer.ggml.scores (float32 array)
	writeGGUFString(&buf, "tokenizer.ggml.scores")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(TypeArray))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(TypeFloat32))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(3))
	for _, f := range []float32{0.0, -1.5, 0.0} {
		_ = binary.Write(&buf, binary.LittleEndian, math.Float32bits(f))
	}

	return buf.Bytes()
}

func writeGGUFString(buf *bytes.Buffer, s string) {
	_ = binary.Write(buf, binary.LittleEndian, uint64(len(s)))
	buf.WriteString(s)
}

func TestInspectAndVerify_ValidGGUF(t *testing.T) {
	dir := t.TempDir()
	raw := buildSyntheticGGUFv3(t)
	sum := sha256.Sum256(raw)
	expectedHash := hex.EncodeToString(sum[:])

	modelPath := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(modelPath, raw, 0o600); err != nil {
		t.Fatal(err)
	}

	info, err := InspectAndVerify(modelPath, VerifyOptions{
		AllowedDir:     dir,
		ExpectedSHA256: expectedHash,
	})
	if err != nil {
		t.Fatalf("InspectAndVerify failed: %v", err)
	}

	if info.Version != 3 {
		t.Errorf("got version %d, want 3", info.Version)
	}
	if info.TensorCount != 291 {
		t.Errorf("got tensor count %d, want 291", info.TensorCount)
	}
	if info.Architecture != "llama" {
		t.Errorf("got architecture %q, want llama", info.Architecture)
	}
	if info.ContextLength != 8192 {
		t.Errorf("got context_length %d, want 8192", info.ContextLength)
	}
	if info.SHA256 != expectedHash {
		t.Errorf("got sha256 %s, want %s", info.SHA256, expectedHash)
	}
}

func TestInspectAndVerify_SecurityRejections(t *testing.T) {
	dir := t.TempDir()
	allowedSub := filepath.Join(dir, "allowed")
	if err := os.MkdirAll(allowedSub, 0o700); err != nil {
		t.Fatal(err)
	}
	raw := buildSyntheticGGUFv3(t)

	// 1. SHA-256 mismatch
	validModel := filepath.Join(allowedSub, "valid.gguf")
	if err := os.WriteFile(validModel, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	_, err := InspectAndVerify(validModel, VerifyOptions{
		ExpectedSHA256: strings.Repeat("a", 64),
	})
	if err == nil || !strings.Contains(err.Error(), "SHA-256 mismatch") {
		t.Fatalf("expected SHA-256 mismatch error, got: %v", err)
	}

	// 2. Path outside AllowedDir
	outsideModel := filepath.Join(dir, "outside.gguf")
	if err := os.WriteFile(outsideModel, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	_, err = InspectAndVerify(outsideModel, VerifyOptions{
		AllowedDir: allowedSub,
	})
	if err == nil || !strings.Contains(err.Error(), "escapes allowed directory") {
		t.Fatalf("expected directory escape error, got: %v", err)
	}

	// 3. World-writable file rejection
	insecureModel := filepath.Join(allowedSub, "insecure.gguf")
	if err := os.WriteFile(insecureModel, raw, 0o666); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(insecureModel, 0o666); err != nil {
		t.Fatal(err)
	}
	_, err = InspectAndVerify(insecureModel, VerifyOptions{})
	if err == nil || !strings.Contains(err.Error(), "world-writable") {
		t.Fatalf("expected world-writable error, got: %v", err)
	}

	// 4. Non-GGUF magic bytes (e.g. CSV content disguised as .gguf)
	fakeGGUF := filepath.Join(allowedSub, "fake.gguf")
	if err := os.WriteFile(fakeGGUF, []byte("id,prompt,secret\n1,hello,world\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	_, err = InspectAndVerify(fakeGGUF, VerifyOptions{})
	if err == nil || !strings.Contains(err.Error(), "invalid magic bytes") {
		t.Fatalf("expected invalid magic bytes error, got: %v", err)
	}
}
