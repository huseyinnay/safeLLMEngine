package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"syscall"
	"time"

	"safellm/internal/engine"
	"safellm/internal/gguf"
	"safellm/internal/netguard"
	"safellm/internal/server"
)

func main() {
	// Capture optional local API token / systemd credential path BEFORE scrubbing process environment.
	apiTokenEnv := os.Getenv("SAFELLM_API_TOKEN")
	_ = os.Unsetenv("SAFELLM_API_TOKEN")
	credsDir := os.Getenv("CREDENTIALS_DIRECTORY")
	_ = os.Unsetenv("CREDENTIALS_DIRECTORY")

	// 1. Immediately lock down memory dumps (RLIMIT_CORE=0, PR_SET_DUMPABLE=0) and outbound network/DNS.
	if err := netguard.HardenProcessMemory(); err != nil {
		fmt.Fprintf(os.Stderr, "[FATAL] bellek güvenlik kilidi uygulanamadı: %v\n", err)
		os.Exit(1)
	}
	netguard.LockdownGoRuntime()

	if len(os.Args) < 2 {
		printUsage()
		os.Exit(2)
	}

	var err error
	switch os.Args[1] {
	case "inspect":
		err = runInspect(os.Args[2:])
	case "audit":
		err = runAudit(os.Args[2:])
	case "serve":
		err = runServe(os.Args[2:], apiTokenEnv, credsDir)
	case "-h", "--help", "help":
		printUsage()
		return
	default:
		printUsage()
		err = fmt.Errorf("bilinmeyen komut: %q", os.Args[1])
	}

	if err != nil {
		fmt.Fprintf(os.Stderr, "[ERROR] %v\n", err)
		os.Exit(1)
	}
}

func printUsage() {
	fmt.Fprintf(os.Stderr, `safeLLMEngine - Zero-Egress (Sıfır Dış Ağ) Yerel GGUF Çalıştırma Servisi

Kullanım:
  safellm inspect --model <model.gguf> [--sha256 <beklenen-hash>]
      GGUF model dosyasının başlık yapısını, mimarisini ve SHA-256 bütünlüğünü çevrimdışı doğrular.

  safellm audit
      Sunucunun veya konteynerin sıfır-dış-ağ (air-gap, Linux CLONE_NEWNET, bellek kilidi) durumunu paket göndermeden denetler.

  safellm serve --model <model.gguf> [seçenekler]
      llama.cpp motorunu izole ortamda (Unix socket üzerinden) başlatır ve sadece sunucu içi API açar.
      Varsayılan dinleme adresi: unix:///tmp/safellm/api.sock (0600 izinli, TCP portu açmaz).
`)
}

func runInspect(args []string) error {
	fs := flag.NewFlagSet("inspect", flag.ContinueOnError)
	modelPath := fs.String("model", "", "Doğrulanacak .gguf model dosyasının yolu (zorunlu)")
	allowedDir := fs.String("allowed-dir", "", "Modelin bulunması gereken izinli üst dizin (isteğe bağlı)")
	expectedSHA := fs.String("sha256", "", "Beklenen 64 karakterlik SHA-256 özeti (isteğe bağlı)")
	skipHash := fs.Bool("skip-sha256", false, "Büyük dosyalarda sadece GGUF başlığını hızlıca oku")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *modelPath == "" {
		return errors.New("--model parametresi zorunludur (ör. --model /models/llama3.gguf)")
	}

	info, err := gguf.InspectAndVerify(*modelPath, gguf.VerifyOptions{
		AllowedDir:     *allowedDir,
		ExpectedSHA256: *expectedSHA,
		ComputeSHA256:  !*skipHash,
	})
	if err != nil {
		return err
	}

	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(info)
}

func runAudit(args []string) error {
	fs := flag.NewFlagSet("audit", flag.ContinueOnError)
	requireAirgap := fs.Bool("require-airgap", false, "Sunucuda dış ağ kartı veya varsayılan ağ geçidi varsa hata kodu ile çık")
	if err := fs.Parse(args); err != nil {
		return err
	}

	audit, err := netguard.InspectNetworkIsolation()
	if err != nil {
		return err
	}

	netnsMode, _, netnsErr := netguard.ProbeNetNSCapability()
	netnsAvailable := netnsErr == nil
	dumpableLocked := netguard.LockProcessDumpable() == nil

	report := map[string]any{
		"go_egress_locked":       true,
		"dns_resolver_disabled":  true,
		"core_dumps_disabled":    true,
		"ptrace_dumpable":        !dumpableLocked,
		"host_air_gapped":        audit.AirGapped,
		"has_default_route":      audit.HasDefaultRoute,
		"external_interfaces":    audit.ExternalInterfaces,
		"engine_netns_supported": netnsAvailable,
		"engine_netns_mode":      netnsMode,
	}
	if netnsErr != nil {
		report["engine_netns_detail"] = netnsErr.Error()
	}

	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(report); err != nil {
		return err
	}

	if *requireAirgap && !audit.AirGapped {
		return errors.New("sunucu air-gapped değil: aktif dış ağ arayüzü veya varsayılan ağ geçidi tespit edildi")
	}
	return nil
}

func runServe(args []string, apiTokenEnv, credsDir string) error {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	modelPath := fs.String("model", "", "Çalıştırılacak .gguf model dosyası (zorunlu)")
	allowedDir := fs.String("allowed-dir", "", "Modelin dışına çıkamayacağı izinli klasör")
	modelSHA := fs.String("model-sha256", "", "Model dosyası için zorunlu SHA-256 doğrulaması")
	skipModelSHA := fs.Bool("skip-model-sha256", false, "Başlangıçta SHA-256 hesaplamasını atla")

	listenAddr := fs.String("listen", "unix:///tmp/safellm/api.sock", "Sadece unix:///yol.sock veya 127.0.0.1:<port>")
	apiTokenFile := fs.String("api-token-file", "", "0600/0400 izinli gizli Bearer token dosyası (önerilen)")
	engineSocket := fs.String("engine-socket", "", "Sidecar/multi-container modu: harici llama-engine Unix soket yolu (ör. /run/safellm-engine/engine.sock)")
	llamaBin := fs.String("llama-bin", "llama-server", "Tek-makine modu: yerel llama-server çalıştırılabilir dosya yolu")
	llamaSHA := fs.String("llama-sha256", "", "llama-server binary dosyası için beklenen SHA-256 özeti")
	runtimeDir := fs.String("runtime-dir", "/tmp/safellm/engine", "Motor Unix soketi için 0700 izinli özel çalışma dizini")

	ctxSize := fs.Int("ctx-size", 4096, "Model bağlam (context) penceresi boyutu")
	gpuLayers := fs.Int("gpu-layers", -1, "GPU katman sayısı (-1 = otomatik %90 VRAM bütçesi + kalanı RAM)")
	vramMaxPct := fs.Int("vram-max-percent", engine.DefaultVRAMMaxPercent, "Maksimum GPU VRAM kullanım yüzdesi (aşarsa kalanı sistem RAM'ine taşınır)")
	threads := fs.Int("threads", 0, "CPU iş parçacığı sayısı (0 = otomatik)")
	maxReqMB := fs.Int64("max-request-mb", 4, "Maksimum istek gövdesi boyutu (MiB)")
	startupTimeout := fs.Duration("startup-timeout", 90*time.Second, "Model yükleme zaman aşımı")

	requireAirgap := fs.Bool("require-airgap", false, "Ana sunucuda/konteynerde dış ağ arayüzü varsa çalışmayı reddet")
	allowUnisolated := fs.Bool("allow-unisolated-engine", false, "TEHLİKELİ: CLONE_NEWNET veya air-gap yoksa bile motoru başlat (sadece geliştirme için)")

	if err := fs.Parse(args); err != nil {
		return err
	}
	if *modelPath == "" {
		return errors.New("--model parametresi zorunludur")
	}

	// Resolve API authentication token: prefer --api-token-file > systemd LoadCredential > env fallback.
	resolvedToken := ""
	switch {
	case *apiTokenFile != "":
		var err error
		resolvedToken, err = server.LoadTokenFile(*apiTokenFile)
		if err != nil {
			return err
		}
	case credsDir != "":
		credPath := credsDir + "/api_token"
		if _, err := os.Stat(credPath); err == nil {
			resolvedToken, err = server.LoadTokenFile(credPath)
			if err != nil {
				return err
			}
		}
	case apiTokenEnv != "":
		fmt.Fprintf(os.Stderr, "[UYARI] SAFELLM_API_TOKEN ortam değişkeni yerine 0600 izinli --api-token-file kullanmanız önerilir.\n")
		resolvedToken = apiTokenEnv
	}

	// 1. Validate local-only bind endpoint (rejects 0.0.0.0, LAN/VPC IPs, and DNS hostnames).
	endpoint, err := netguard.ValidateLocalEndpoint(*listenAddr)
	if err != nil {
		return err
	}

	// 2. Optionally require the entire VM/container itself to be air-gapped.
	if *requireAirgap {
		audit, err := netguard.InspectNetworkIsolation()
		if err != nil {
			return err
		}
		if !audit.AirGapped {
			return fmt.Errorf("require-airgap aktif: dış ağ arayüzü bulundu (%v); konteyneri --network=none ile başlatın", audit.ExternalInterfaces)
		}
	}

	// 3. Offline GGUF format & integrity verification.
	modelInfo, err := gguf.InspectAndVerify(*modelPath, gguf.VerifyOptions{
		AllowedDir:     *allowedDir,
		ExpectedSHA256: *modelSHA,
		ComputeSHA256:  !*skipModelSHA,
	})
	if err != nil {
		return err
	}

	// 4. Connect to sidecar engine container OR spawn isolated local llama-server.
	ctx, stopSignals := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stopSignals()

	fmt.Fprintf(os.Stderr, "[safeLLMEngine] GGUF doğrulandı: mimari=%s versiyon=v%d tensör=%d\n",
		modelInfo.Architecture, modelInfo.Version, modelInfo.TensorCount)

	var engClient server.EngineClient
	var stopEngine func() error = func() error { return nil }

	if *engineSocket != "" {
		extClient, err := engine.NewExternalClient(engine.ExternalConfig{
			SocketPath:     *engineSocket,
			StartupTimeout: *startupTimeout,
		})
		if err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "[safeLLMEngine] Sidecar motor soketi bekleniyor (%s)...\n", *engineSocket)
		if err := extClient.WaitReady(ctx); err != nil {
			return err
		}
		engClient = extClient
	} else {
		resolvedGPULayers := *gpuLayers
		if resolvedGPULayers < 0 {
			if engine.DetectNVIDIACUDA() {
				if totMiB, freeMiB, ok := engine.QueryNVIDIAMemoryMiB(); ok {
					plan := engine.PlanVRAMAllocation(modelInfo.SizeBytes, *ctxSize, totMiB, freeMiB, *vramMaxPct)
					fmt.Fprintf(os.Stderr, "[safeLLMEngine] Donanım: NVIDIA CUDA | %s\n", plan.Summary)
				} else {
					fmt.Fprintf(os.Stderr, "[safeLLMEngine] Donanım: NVIDIA CUDA algılandı (otomatik VRAM koruma aktif)\n")
				}
			} else {
				resolvedGPULayers = 0
				fmt.Fprintf(os.Stderr, "[safeLLMEngine] Donanım: NVIDIA CUDA bulunamadı, CPU moduna geçiliyor (--gpu-layers=0)\n")
			}
		}

		sup, err := engine.NewSupervisor(engine.Config{
			BinaryPath:      *llamaBin,
			BinarySHA256:    *llamaSHA,
			Model:           modelInfo,
			RuntimeDir:      *runtimeDir,
			ContextSize:     *ctxSize,
			GPULayers:       resolvedGPULayers,
			VRAMMaxPercent:  *vramMaxPct,
			Threads:         *threads,
			StartupTimeout:  *startupTimeout,
			AllowUnisolated: *allowUnisolated,
		})
		if err != nil {
			return err
		}

		fmt.Fprintf(os.Stderr, "[safeLLMEngine] İzole çıkarım motoru başlatılıyor...\n")
		if err := sup.Start(ctx); err != nil {
			return err
		}
		engClient = sup
		stopEngine = sup.Stop
	}
	defer func() {
		_ = stopEngine()
	}()

	// Lock PR_SET_DUMPABLE=0 and PR_SET_NO_NEW_PRIVS=1 right after isolated engine setup,
	// strictly before the API server accepts any prompt traffic.
	if err := netguard.LockProcessDumpable(); err != nil {
		return fmt.Errorf("bellek ptrace kilidi uygulanamadı: %w", err)
	}

	apiSrv, err := server.New(server.Config{
		Endpoint:       endpoint,
		Engine:         engClient,
		Model:          modelInfo,
		AllowedDir:     *allowedDir,
		APIToken:       resolvedToken,
		MaxRequestSize: (*maxReqMB) * 1024 * 1024,
	})
	if err != nil {
		return err
	}

	errCh := make(chan error, 1)
	go func() {
		errCh <- apiSrv.Start()
	}()

	// Log ONLY startup metadata — zero prompts or requests are ever logged.
	fmt.Fprintf(os.Stderr, "[safeLLMEngine] HAZIR | izolasyon=%s | dinleme=%s://%s | prompt-kaydı=KAPALI\n",
		engClient.IsolationMode(), endpoint.Network, endpoint.Address)

	select {
	case <-ctx.Done():
		fmt.Fprintf(os.Stderr, "\n[safeLLMEngine] Güvenli kapatma başlatıldı, soketler temizleniyor...\n")
		shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = apiSrv.Shutdown(shutCtx)
		return stopEngine()
	case srvErr := <-errCh:
		return srvErr
	}
}
