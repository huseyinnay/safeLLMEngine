package gguf

import (
	"bufio"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
)

const (
	MagicGGUF = "GGUF"

	maxKeyLength      = 4096
	maxStringLength   = 16 * 1024 * 1024 // 16 MiB cap for single metadata string
	maxMetadataKV     = 65536
	maxArrayElements  = 2_000_000
	maxArrayRecursion = 4
)

// ValueType represents GGUF metadata value types per the GGUF v2/v3 specification.
type ValueType uint32

const (
	TypeUint8   ValueType = 0
	TypeInt8    ValueType = 1
	TypeUint16  ValueType = 2
	TypeInt16   ValueType = 3
	TypeUint32  ValueType = 4
	TypeInt32   ValueType = 5
	TypeFloat32 ValueType = 6
	TypeBool    ValueType = 7
	TypeString  ValueType = 8
	TypeArray   ValueType = 9
	TypeUint64  ValueType = 10
	TypeInt64   ValueType = 11
	TypeFloat64 ValueType = 12
)

// ModelInfo holds validated metadata extracted from a local .gguf file.
type ModelInfo struct {
	Path            string            `json:"path"`
	SizeBytes       int64             `json:"size_bytes"`
	SHA256          string            `json:"sha256,omitempty"`
	Version         uint32            `json:"gguf_version"`
	TensorCount     uint64            `json:"tensor_count"`
	MetadataKVCount uint64            `json:"metadata_kv_count"`
	Architecture    string            `json:"architecture,omitempty"`
	Name            string            `json:"name,omitempty"`
	FileType        uint32            `json:"file_type,omitempty"`
	ContextLength   uint64            `json:"context_length,omitempty"`
	BlockCount      uint64            `json:"block_count,omitempty"`
	EmbeddingLength uint64            `json:"embedding_length,omitempty"`
	Attributes      map[string]string `json:"attributes,omitempty"`
}

// VerifyOptions controls security checks applied to a GGUF model file before loading.
type VerifyOptions struct {
	AllowedDir     string // Optional base directory the resolved model must reside inside
	ExpectedSHA256 string // Optional hex-encoded SHA-256 digest (strongly recommended in production)
	ComputeSHA256  bool   // Compute SHA-256 even when ExpectedSHA256 is empty
}

// InspectAndVerify validates file permissions, path confinement, optional SHA-256 hash,
// and parses the GGUF v2/v3 header to ensure the file is a valid GGUF model.
func InspectAndVerify(modelPath string, opts VerifyOptions) (*ModelInfo, error) {
	if strings.TrimSpace(modelPath) == "" {
		return nil, errors.New("gguf: model path cannot be empty")
	}

	resolvedPath, err := filepath.EvalSymlinks(modelPath)
	if err != nil {
		return nil, fmt.Errorf("gguf: cannot resolve model path: %w", err)
	}
	absPath, err := filepath.Abs(resolvedPath)
	if err != nil {
		return nil, fmt.Errorf("gguf: cannot get absolute path: %w", err)
	}

	if strings.ToLower(filepath.Ext(absPath)) != ".gguf" {
		return nil, fmt.Errorf("gguf: file must have .gguf extension, got %q", filepath.Ext(absPath))
	}

	if opts.AllowedDir != "" {
		allowedResolved, err := filepath.EvalSymlinks(opts.AllowedDir)
		if err != nil {
			return nil, fmt.Errorf("gguf: cannot resolve allowed model directory: %w", err)
		}
		allowedAbs, err := filepath.Abs(allowedResolved)
		if err != nil {
			return nil, fmt.Errorf("gguf: cannot resolve absolute allowed directory: %w", err)
		}
		rel, err := filepath.Rel(allowedAbs, absPath)
		if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			return nil, fmt.Errorf("gguf: model path %q escapes allowed directory %q", absPath, allowedAbs)
		}
	}

	stat, err := os.Stat(absPath)
	if err != nil {
		return nil, fmt.Errorf("gguf: stat failed: %w", err)
	}
	if !stat.Mode().IsRegular() {
		return nil, errors.New("gguf: model path must be a regular file")
	}
	// Reject world-writable model files to prevent local tampering on shared VMs.
	if stat.Mode().Perm()&0o002 != 0 {
		return nil, fmt.Errorf("gguf: insecure file permissions %#o (file is world-writable)", stat.Mode().Perm())
	}

	f, err := os.Open(absPath)
	if err != nil {
		return nil, fmt.Errorf("gguf: open failed: %w", err)
	}
	defer f.Close()

	info, err := ParseHeader(f)
	if err != nil {
		return nil, err
	}
	info.Path = absPath
	info.SizeBytes = stat.Size()

	needHash := opts.ComputeSHA256 || opts.ExpectedSHA256 != ""
	if needHash {
		if _, err := f.Seek(0, io.SeekStart); err != nil {
			return nil, fmt.Errorf("gguf: seek start for hashing failed: %w", err)
		}
		h := sha256.New()
		if _, err := io.Copy(h, f); err != nil {
			return nil, fmt.Errorf("gguf: hashing failed: %w", err)
		}
		actualHex := hex.EncodeToString(h.Sum(nil))
		info.SHA256 = actualHex

		if opts.ExpectedSHA256 != "" {
			expectedHex := strings.ToLower(strings.TrimSpace(opts.ExpectedSHA256))
			if len(expectedHex) != 64 {
				return nil, errors.New("gguf: expected SHA-256 must be a 64-character hex string")
			}
			if subtle.ConstantTimeCompare([]byte(actualHex), []byte(expectedHex)) != 1 {
				return nil, fmt.Errorf("gguf: SHA-256 mismatch (expected %s, got %s)", expectedHex, actualHex)
			}
		}
	}

	return info, nil
}

// ParseHeader reads and validates a GGUF v2 or v3 binary header from r.
func ParseHeader(r io.Reader) (*ModelInfo, error) {
	br := bufio.NewReaderSize(r, 64*1024)

	var magic [4]byte
	if _, err := io.ReadFull(br, magic[:]); err != nil {
		return nil, fmt.Errorf("gguf: failed reading magic bytes: %w", err)
	}
	if string(magic[:]) != MagicGGUF {
		return nil, fmt.Errorf("gguf: invalid magic bytes %q (expected %q)", string(magic[:]), MagicGGUF)
	}

	var version uint32
	if err := binary.Read(br, binary.LittleEndian, &version); err != nil {
		return nil, fmt.Errorf("gguf: failed reading version: %w", err)
	}
	if version != 2 && version != 3 {
		return nil, fmt.Errorf("gguf: unsupported GGUF version %d (supported: 2, 3)", version)
	}

	var tensorCount, kvCount uint64
	if err := binary.Read(br, binary.LittleEndian, &tensorCount); err != nil {
		return nil, fmt.Errorf("gguf: failed reading tensor count: %w", err)
	}
	if err := binary.Read(br, binary.LittleEndian, &kvCount); err != nil {
		return nil, fmt.Errorf("gguf: failed reading metadata kv count: %w", err)
	}
	if kvCount > maxMetadataKV {
		return nil, fmt.Errorf("gguf: metadata kv count %d exceeds safety limit %d", kvCount, maxMetadataKV)
	}

	info := &ModelInfo{
		Version:         version,
		TensorCount:     tensorCount,
		MetadataKVCount: kvCount,
		Attributes:      make(map[string]string),
	}

	for i := uint64(0); i < kvCount; i++ {
		key, err := readString(br, maxKeyLength)
		if err != nil {
			return nil, fmt.Errorf("gguf: metadata[%d] key error: %w", i, err)
		}

		var rawType uint32
		if err := binary.Read(br, binary.LittleEndian, &rawType); err != nil {
			return nil, fmt.Errorf("gguf: metadata[%q] type error: %w", key, err)
		}
		vType := ValueType(rawType)

		val, err := readValue(br, vType, 0)
		if err != nil {
			return nil, fmt.Errorf("gguf: metadata[%q] value error: %w", key, err)
		}

		populateModelInfo(info, key, val)
	}

	return info, nil
}

func populateModelInfo(info *ModelInfo, key string, val any) {
	switch key {
	case "general.architecture":
		if s, ok := val.(string); ok {
			info.Architecture = s
			info.Attributes[key] = s
		}
	case "general.name":
		if s, ok := val.(string); ok {
			info.Name = s
			info.Attributes[key] = s
		}
	case "general.file_type":
		if u, ok := toUint64(val); ok {
			info.FileType = uint32(u)
			info.Attributes[key] = fmt.Sprintf("%d", u)
		}
	case "general.quantization_version", "tokenizer.ggml.model":
		info.Attributes[key] = fmt.Sprintf("%v", val)
	}

	if strings.HasSuffix(key, ".context_length") {
		if u, ok := toUint64(val); ok {
			info.ContextLength = u
			info.Attributes[key] = fmt.Sprintf("%d", u)
		}
	} else if strings.HasSuffix(key, ".block_count") {
		if u, ok := toUint64(val); ok {
			info.BlockCount = u
			info.Attributes[key] = fmt.Sprintf("%d", u)
		}
	} else if strings.HasSuffix(key, ".embedding_length") {
		if u, ok := toUint64(val); ok {
			info.EmbeddingLength = u
			info.Attributes[key] = fmt.Sprintf("%d", u)
		}
	}
}

func toUint64(v any) (uint64, bool) {
	switch n := v.(type) {
	case uint8:
		return uint64(n), true
	case uint16:
		return uint64(n), true
	case uint32:
		return uint64(n), true
	case uint64:
		return n, true
	case int32:
		if n >= 0 {
			return uint64(n), true
		}
	case int64:
		if n >= 0 {
			return uint64(n), true
		}
	}
	return 0, false
}

func readString(r *bufio.Reader, maxLen uint64) (string, error) {
	var length uint64
	if err := binary.Read(r, binary.LittleEndian, &length); err != nil {
		return "", err
	}
	if length > maxLen {
		return "", fmt.Errorf("string length %d exceeds limit %d", length, maxLen)
	}
	buf := make([]byte, length)
	if _, err := io.ReadFull(r, buf); err != nil {
		return "", err
	}
	return string(buf), nil
}

func fixedTypeSize(t ValueType) int64 {
	switch t {
	case TypeUint8, TypeInt8, TypeBool:
		return 1
	case TypeUint16, TypeInt16:
		return 2
	case TypeUint32, TypeInt32, TypeFloat32:
		return 4
	case TypeUint64, TypeInt64, TypeFloat64:
		return 8
	default:
		return 0
	}
}

func readValue(r *bufio.Reader, t ValueType, depth int) (any, error) {
	if depth > maxArrayRecursion {
		return nil, errors.New("nested array depth exceeded")
	}

	switch t {
	case TypeUint8:
		b, err := r.ReadByte()
		return b, err
	case TypeInt8:
		b, err := r.ReadByte()
		return int8(b), err
	case TypeBool:
		b, err := r.ReadByte()
		if err != nil {
			return nil, err
		}
		if b != 0 && b != 1 {
			return nil, fmt.Errorf("invalid bool byte %d", b)
		}
		return b == 1, nil
	case TypeUint16:
		var v uint16
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case TypeInt16:
		var v int16
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case TypeUint32:
		var v uint32
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case TypeInt32:
		var v int32
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case TypeFloat32:
		var bits uint32
		if err := binary.Read(r, binary.LittleEndian, &bits); err != nil {
			return nil, err
		}
		return math.Float32frombits(bits), nil
	case TypeUint64:
		var v uint64
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case TypeInt64:
		var v int64
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case TypeFloat64:
		var bits uint64
		if err := binary.Read(r, binary.LittleEndian, &bits); err != nil {
			return nil, err
		}
		return math.Float64frombits(bits), nil
	case TypeString:
		return readString(r, maxStringLength)
	case TypeArray:
		var rawElemType uint32
		if err := binary.Read(r, binary.LittleEndian, &rawElemType); err != nil {
			return nil, err
		}
		var count uint64
		if err := binary.Read(r, binary.LittleEndian, &count); err != nil {
			return nil, err
		}
		if count > maxArrayElements {
			return nil, fmt.Errorf("array element count %d exceeds safety limit %d", count, maxArrayElements)
		}
		elemType := ValueType(rawElemType)
		// Fast-discard large primitive arrays (e.g. tokenizer scores/token types) without allocating RAM.
		if sz := fixedTypeSize(elemType); sz > 0 {
			totalBytes := int64(count) * sz
			if _, err := io.CopyN(io.Discard, r, totalBytes); err != nil {
				return nil, err
			}
			return fmt.Sprintf("[array len=%d]", count), nil
		}
		for i := uint64(0); i < count; i++ {
			if elemType == TypeString {
				if err := skipString(r, maxStringLength); err != nil {
					return nil, err
				}
				continue
			}
			if _, err := readValue(r, elemType, depth+1); err != nil {
				return nil, err
			}
		}
		return fmt.Sprintf("[array len=%d]", count), nil
	default:
		return nil, fmt.Errorf("unknown GGUF value type %d", t)
	}
}

func skipString(r *bufio.Reader, maxLen uint64) error {
	var length uint64
	if err := binary.Read(r, binary.LittleEndian, &length); err != nil {
		return err
	}
	if length > maxLen {
		return fmt.Errorf("array string length %d exceeds limit %d", length, maxLen)
	}
	_, err := io.CopyN(io.Discard, r, int64(length))
	return err
}
