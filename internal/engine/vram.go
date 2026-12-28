package engine

import (
	"context"
	"fmt"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

const (
	// DefaultVRAMMaxPercent caps total GPU VRAM usage at 90% so desktop/OS compositors never stutter.
	DefaultVRAMMaxPercent = 90
	minVRAMReserveMiB     = 512
)

// VRAMPlan describes how model layers/tensors should be distributed between GPU VRAM and System RAM.
type VRAMPlan struct {
	Mode              string // "cpu", "gpu-full", "gpu-hybrid-90pct"
	NGPULayersArg     string // "0" or "auto"
	FitEnabled        bool
	FitTargetMiB      int64 // Free VRAM margin enforced by --fit-target
	TotalVRAMMiB      int64
	FreeVRAMMiB       int64
	BudgetVRAMMiB     int64
	EstimatedModelMiB int64
	SpillsToRAM       bool
	Summary           string
}

// EstimateModelVRAMMiB estimates the VRAM footprint (weights + KV/compute buffer) of a GGUF file.
func EstimateModelVRAMMiB(modelSizeBytes int64, ctxSize int) int64 {
	if ctxSize <= 0 {
		ctxSize = 4096
	}
	weightsMiB := modelSizeBytes / (1024 * 1024)
	if weightsMiB < 1 {
		weightsMiB = 1
	}
	// Base CUDA compute + KV overhead (~512 MiB base + ~256 MiB per 4K context).
	kvOverheadMiB := int64(512 + (ctxSize*256)/4096)
	return weightsMiB + kvOverheadMiB
}

// PlanVRAMAllocation decides whether a model fits inside maxPercent (default 90%) of GPU VRAM,
// or must cap GPU usage at maxPercent and spill the remaining layers/experts into system RAM.
func PlanVRAMAllocation(modelSizeBytes int64, ctxSize int, totalVRAMMiB, freeVRAMMiB int64, maxPercent int) VRAMPlan {
	if maxPercent <= 0 || maxPercent >= 100 {
		maxPercent = DefaultVRAMMaxPercent
	}
	estMiB := EstimateModelVRAMMiB(modelSizeBytes, ctxSize)

	if totalVRAMMiB <= 0 {
		return VRAMPlan{
			Mode:              "cpu",
			NGPULayersArg:     "0",
			EstimatedModelMiB: estMiB,
			Summary:           "GPU VRAM bilgisi yok -> CPU modu (--n-gpu-layers=0)",
		}
	}

	reserveMiB := (totalVRAMMiB * int64(100-maxPercent)) / 100
	if reserveMiB < minVRAMReserveMiB {
		reserveMiB = minVRAMReserveMiB
	}

	budgetMiB := freeVRAMMiB - reserveMiB
	if budgetMiB <= 256 {
		return VRAMPlan{
			Mode:              "cpu",
			NGPULayersArg:     "0",
			TotalVRAMMiB:      totalVRAMMiB,
			FreeVRAMMiB:       freeVRAMMiB,
			BudgetVRAMMiB:     0,
			EstimatedModelMiB: estMiB,
			SpillsToRAM:       true,
			Summary: fmt.Sprintf(
				"VRAM dolu (boş=%d MiB <= koruma payı=%d MiB) -> sistem kasmasını önlemek için CPU RAM moduna geçildi",
				freeVRAMMiB, reserveMiB,
			),
		}
	}

	// If model would fill or exceed the allowed VRAM budget (e.g. 21 GB model on 16 GB VRAM),
	// cap VRAM usage strictly at maxPercent (keeping reserveMiB free) and spill the rest to RAM.
	if estMiB >= budgetMiB {
		return VRAMPlan{
			Mode:              "gpu-hybrid-90pct",
			NGPULayersArg:     "auto",
			FitEnabled:        true,
			FitTargetMiB:      reserveMiB,
			TotalVRAMMiB:      totalVRAMMiB,
			FreeVRAMMiB:       freeVRAMMiB,
			BudgetVRAMMiB:     budgetMiB,
			EstimatedModelMiB: estMiB,
			SpillsToRAM:       true,
			Summary: fmt.Sprintf(
				"VRAM Koruma AKTİF: model (~%d MiB) %%%d VRAM bütçesini (%d MiB / toplam %d MiB) aşıyor -> en az %d MiB VRAM boş bırakılıp kalanı RAM'e taşınıyor",
				estMiB, maxPercent, budgetMiB, totalVRAMMiB, reserveMiB,
			),
		}
	}

	return VRAMPlan{
		Mode:              "gpu-full",
		NGPULayersArg:     "all",
		FitEnabled:        false,
		FitTargetMiB:      reserveMiB,
		TotalVRAMMiB:      totalVRAMMiB,
		FreeVRAMMiB:       freeVRAMMiB,
		BudgetVRAMMiB:     budgetMiB,
		EstimatedModelMiB: estMiB,
		SpillsToRAM:       false,
		Summary: fmt.Sprintf(
			"VRAM Uygun: modelin tamamı (~%d MiB) %%%d VRAM bütçesine (%d MiB / toplam %d MiB) sığıyor -> tamamı doğrudan GPU'da",
			estMiB, maxPercent, budgetMiB, totalVRAMMiB,
		),
	}
}

// QueryNVIDIAMemoryMiB queries local GPU 0 total and free VRAM (in MiB) via nvidia-smi without network access.
func QueryNVIDIAMemoryMiB() (totalMiB, freeMiB int64, ok bool) {
	bin, err := exec.LookPath("nvidia-smi")
	if err != nil {
		return 0, 0, false
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	out, err := exec.CommandContext(ctx, bin,
		"--query-gpu=memory.total,memory.free",
		"--format=csv,noheader,nounits",
	).Output()
	if err != nil {
		return 0, 0, false
	}
	return parseNvidiaSmiCSV(string(out))
}

func parseNvidiaSmiCSV(raw string) (totalMiB, freeMiB int64, ok bool) {
	line := strings.TrimSpace(raw)
	if idx := strings.IndexByte(line, '\n'); idx >= 0 {
		line = strings.TrimSpace(line[:idx])
	}
	parts := strings.Split(line, ",")
	if len(parts) < 2 {
		return 0, 0, false
	}
	tot, err1 := strconv.ParseInt(strings.TrimSpace(parts[0]), 10, 64)
	free, err2 := strconv.ParseInt(strings.TrimSpace(parts[1]), 10, 64)
	if err1 != nil || err2 != nil || tot <= 0 || free < 0 {
		return 0, 0, false
	}
	return tot, free, true
}
