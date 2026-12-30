package gguf

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

var splitShardRe = regexp.MustCompile(`^(.*)-(\d{5})-of-(\d{5})\.gguf$`)

// ParseSplitShard parses a standard llama.cpp split GGUF filename like
// "Model-00001-of-00002.gguf". Returns ok=false for single-file models.
func ParseSplitShard(filename string) (prefix string, index, total int, ok bool) {
	base := filepath.Base(filename)
	m := splitShardRe.FindStringSubmatch(base)
	if len(m) != 4 {
		return "", 0, 0, false
	}
	idx, err1 := strconv.Atoi(m[2])
	tot, err2 := strconv.Atoi(m[3])
	if err1 != nil || err2 != nil || idx < 1 || tot < 2 || idx > tot {
		return "", 0, 0, false
	}
	return m[1], idx, tot, true
}

// IsSecondarySplitShard reports true for shard 2..N of a split GGUF model
// (e.g. "*-00002-of-00002.gguf"), which llama-server loads automatically from shard 1.
func IsSecondarySplitShard(filename string) bool {
	_, idx, _, ok := ParseSplitShard(filename)
	return ok && idx > 1
}

// TotalModelSizeBytes returns the file size for single-file GGUF models, or the sum
// of all shard sizes (00001..total) when given shard 1 of a split GGUF model.
func TotalModelSizeBytes(fullPath string, fallbackSize int64) int64 {
	dir := filepath.Dir(fullPath)
	prefix, idx, total, ok := ParseSplitShard(filepath.Base(fullPath))
	if !ok || idx != 1 {
		return fallbackSize
	}

	var sum int64
	for i := 1; i <= total; i++ {
		shardName := fmt.Sprintf("%s-%05d-of-%05d.gguf", prefix, i, total)
		st, err := os.Stat(filepath.Join(dir, shardName))
		if err != nil || !st.Mode().IsRegular() {
			continue
		}
		sum += st.Size()
	}
	if sum <= 0 {
		return fallbackSize
	}
	return sum
}

// DisplayModelName strips "-00001-of-00002.gguf" suffix when generating a friendly fallback label.
func DisplayModelName(filename string) string {
	if prefix, _, _, ok := ParseSplitShard(filename); ok {
		return prefix
	}
	return strings.TrimSuffix(filepath.Base(filename), filepath.Ext(filename))
}
