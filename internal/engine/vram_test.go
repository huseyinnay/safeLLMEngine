package engine

import "testing"

func TestPlanVRAMAllocation(t *testing.T) {
	const mib = 1024 * 1024

	// Case 1: 7B Q4_K_M (~4.5 GiB) on 16 GiB VRAM (15 GiB free) -> fits completely, direct all-GPU load
	pSmall := PlanVRAMAllocation(4500*mib, 4096, 16376, 15300, 90)
	if pSmall.SpillsToRAM || pSmall.Mode != "gpu-full" || pSmall.NGPULayersArg != "all" || pSmall.FitEnabled {
		t.Fatalf("expected 7B model to load all on GPU directly, got %+v", pSmall)
	}

	// Case 2: 35B MoE Q4_K_M (~21 GiB) on 16 GiB VRAM -> exceeds 90% VRAM -> caps VRAM at 90% and spills to RAM
	pLarge16 := PlanVRAMAllocation(21000*mib, 4096, 16376, 15300, 90)
	if !pLarge16.SpillsToRAM || pLarge16.Mode != "gpu-hybrid-90pct" || pLarge16.FitTargetMiB != 1637 {
		t.Fatalf("expected 16GB GPU 90%% cap (reserve 1637), got %+v", pLarge16)
	}

	// Case 2b: Dynamic 32 GiB GPU (32768 MiB) -> 21 GiB model fits completely; 31 GiB model triggers 90% cap (reserve 3276 MiB)
	pFits32 := PlanVRAMAllocation(21000*mib, 4096, 32768, 31500, 90)
	if pFits32.SpillsToRAM || pFits32.NGPULayersArg != "all" {
		t.Fatalf("expected 21GB model to fit completely on 32GB GPU, got %+v", pFits32)
	}
	pLarge32 := PlanVRAMAllocation(31000*mib, 4096, 32768, 31500, 90)
	if !pLarge32.SpillsToRAM || pLarge32.Mode != "gpu-hybrid-90pct" || pLarge32.FitTargetMiB != 3276 {
		t.Fatalf("expected 31GB model on 32GB GPU to cap at 90%% (reserve 3276 MiB), got %+v", pLarge32)
	}

	// Case 3: VRAM already >90% consumed by other apps -> falls back to CPU RAM safely
	pSaturated := PlanVRAMAllocation(4500*mib, 4096, 16376, 1200, 90)
	if pSaturated.Mode != "cpu" || pSaturated.NGPULayersArg != "0" {
		t.Fatalf("expected saturated GPU to fall back to CPU, got mode=%s ngl=%s", pSaturated.Mode, pSaturated.NGPULayersArg)
	}
}

func TestParseNvidiaSmiCSV(t *testing.T) {
	tot, free, ok := parseNvidiaSmiCSV("16376, 10948\n")
	if !ok || tot != 16376 || free != 10948 {
		t.Fatalf("unexpected parse result: tot=%d free=%d ok=%v", tot, free, ok)
	}
}
