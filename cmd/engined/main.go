package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"safellm/internal/engine"
	"safellm/internal/gguf"
	"safellm/internal/netguard"
)

type engineStatus struct {
	State       string `json:"state"` // "starting", "ready", "switching", "error"
	ActiveModel string `json:"active_model"`
	TargetModel string `json:"target_model,omitempty"`
	VRAMMode    string `json:"vram_mode,omitempty"`
	LastError   string `json:"error,omitempty"`
}

type manager struct {
	llamaBin       string
	modelsDir      string
	engineSocket   string
	ctxSize        int
	vramMaxPercent int
	manualNGL      string
	reasoningMode  string
	healthClient   *http.Client

	mu          sync.Mutex
	cmd         *exec.Cmd
	exitCh      chan error
	state       string
	activeModel string
	targetModel string
	vramMode    string
	lastError   string
}

func main() {
	netguard.LockdownGoRuntime()
	if err := netguard.HardenProcessMemory(); err != nil {
		fmt.Fprintf(os.Stderr, "[engined] FATAL: memory lockdown failed: %v\n", err)
		os.Exit(1)
	}

	modelsDir := envOr("MODELS_DIR", "/models")
	initialModelPath := envOr("MODEL_PATH", filepath.Join(modelsDir, "model.gguf"))
	engineSocket := envOr("ENGINE_SOCKET", "/run/safellm-engine/engine.sock")
	controlSocket := envOr("CONTROL_SOCKET", filepath.Join(filepath.Dir(engineSocket), "control.sock"))
	llamaBin := envOr("LLAMA_BIN", "/usr/local/bin/llama-server")
	ctxSize := envInt("CTX_SIZE", 4096)
	vramMaxPct := envInt("VRAM_MAX_PERCENT", engine.DefaultVRAMMaxPercent)
	manualNGL := strings.TrimSpace(os.Getenv("GPU_LAYERS"))
	reasoningMode := strings.ToLower(envOr("REASONING_MODE", "off"))
	switch reasoningMode {
	case "on", "off", "auto":
	default:
		reasoningMode = "off"
	}

	dialer := &net.Dialer{Timeout: 2 * time.Second}
	healthClient := &http.Client{
		Timeout: 2 * time.Second,
		Transport: &http.Transport{
			DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
				return dialer.DialContext(ctx, "unix", engineSocket)
			},
		},
	}

	mgr := &manager{
		llamaBin:       llamaBin,
		modelsDir:      modelsDir,
		engineSocket:   engineSocket,
		ctxSize:        ctxSize,
		vramMaxPercent: vramMaxPct,
		manualNGL:      manualNGL,
		reasoningMode:  reasoningMode,
		healthClient:   healthClient,
		state:          "starting",
	}

	// Start private 0600 control socket in RAM tmpfs immediately so gateway can observe startup/switching.
	_ = os.Remove(controlSocket)
	ln, err := net.Listen("unix", controlSocket)
	if err != nil {
		fmt.Fprintf(os.Stderr, "[engined] FATAL: control socket listen failed: %v\n", err)
		os.Exit(1)
	}
	if err := os.Chmod(controlSocket, 0o600); err != nil {
		fmt.Fprintf(os.Stderr, "[engined] FATAL: control socket chmod 0600 failed: %v\n", err)
		os.Exit(1)
	}

	mux := http.NewServeMux()
	mux.HandleFunc("GET /internal/status", mgr.handleStatus)
	mux.HandleFunc("POST /internal/switch", mgr.handleSwitch)

	ctrlSrv := &http.Server{
		Handler:           mux,
		ReadHeaderTimeout: 5 * time.Second,
		ErrorLog:          log.New(io.Discard, "", 0),
	}
	go func() {
		if err := ctrlSrv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			fmt.Fprintf(os.Stderr, "[engined] control server error: %v\n", err)
		}
	}()

	initialName := filepath.Base(initialModelPath)
	if err := mgr.startModelSync(context.Background(), initialName); err != nil {
		fmt.Fprintf(os.Stderr, "[engined] FATAL: initial model load failed (%s): %v\n", initialName, err)
		os.Exit(1)
	}

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	sig := <-sigCh
	fmt.Fprintf(os.Stderr, "[engined] received %s; shutting down llama-server cleanly...\n", sig)

	shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = ctrlSrv.Shutdown(shutCtx)
	_ = os.Remove(controlSocket)
	mgr.stopCurrentProcess()
}

func (m *manager) handleStatus(w http.ResponseWriter, _ *http.Request) {
	m.mu.Lock()
	st := engineStatus{
		State:       m.state,
		ActiveModel: m.activeModel,
		TargetModel: m.targetModel,
		VRAMMode:    m.vramMode,
		LastError:   m.lastError,
	}
	m.mu.Unlock()

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(st)
}

func (m *manager) handleSwitch(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, 4096)
	defer r.Body.Close()

	var body struct {
		Model string `json:"model"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeCtrlErr(w, http.StatusBadRequest, "invalid JSON")
		return
	}

	filename := strings.TrimSpace(body.Model)
	if filename == "" || filepath.Base(filename) != filename || strings.Contains(filename, "..") {
		writeCtrlErr(w, http.StatusBadRequest, "invalid model filename")
		return
	}

	fullPath := filepath.Join(m.modelsDir, filename)
	if _, err := gguf.InspectAndVerify(fullPath, gguf.VerifyOptions{
		AllowedDir:    m.modelsDir,
		ComputeSHA256: false,
	}); err != nil {
		writeCtrlErr(w, http.StatusBadRequest, "model verification failed: "+err.Error())
		return
	}

	m.mu.Lock()
	if m.state == "switching" || m.state == "starting" {
		curTarget := m.targetModel
		m.mu.Unlock()
		writeCtrlErr(w, http.StatusConflict, "model switch already in progress: "+curTarget)
		return
	}
	if m.state == "ready" && m.activeModel == filename {
		st := engineStatus{
			State:       m.state,
			ActiveModel: m.activeModel,
			VRAMMode:    m.vramMode,
		}
		m.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(st)
		return
	}

	m.state = "switching"
	m.targetModel = filename
	m.lastError = ""
	st := engineStatus{
		State:       m.state,
		ActiveModel: m.activeModel,
		TargetModel: m.targetModel,
		VRAMMode:    m.vramMode,
	}
	m.mu.Unlock()

	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
		defer cancel()
		if err := m.startModelSync(ctx, filename); err != nil {
			fmt.Fprintf(os.Stderr, "[engined] model switch to %s failed: %v\n", filename, err)
			m.mu.Lock()
			m.state = "error"
			m.lastError = err.Error()
			m.targetModel = ""
			m.mu.Unlock()
		}
	}()

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusAccepted)
	_ = json.NewEncoder(w).Encode(st)
}

func (m *manager) startModelSync(ctx context.Context, filename string) error {
	fullPath := filepath.Join(m.modelsDir, filename)
	info, err := gguf.InspectAndVerify(fullPath, gguf.VerifyOptions{
		AllowedDir:    m.modelsDir,
		ComputeSHA256: false,
	})
	if err != nil {
		return err
	}

	// Stop any running llama-server first so GPU VRAM is completely released before planning the new model.
	m.stopCurrentProcess()
	// Give CUDA driver a brief moment to reclaim freed VRAM pages.
	time.Sleep(400 * time.Millisecond)

	totalModelBytes := gguf.TotalModelSizeBytes(info.Path, info.SizeBytes)
	nglArg, fitArgs, vramMode, summary := m.resolveComputeArgs(totalModelBytes)
	fmt.Fprintf(os.Stderr, "[llama-engine] model=%s | %s\n", filename, summary)

	_ = os.Remove(m.engineSocket)

	args := []string{
		"--model", info.Path,
		"--host", m.engineSocket,
		"--ctx-size", strconv.Itoa(m.ctxSize),
		"--n-gpu-layers", nglArg,
		"--reasoning", m.reasoningMode,
	}
	args = append(args, fitArgs...)
	args = append(args, "--no-webui", "--log-disable")

	cmd := exec.Command(m.llamaBin, args...)
	cmd.Stdout = io.Discard
	cmd.Stderr = io.Discard

	if err := cmd.Start(); err != nil {
		return fmt.Errorf("failed starting llama-server: %w", err)
	}

	exitCh := make(chan error, 1)
	go func() {
		exitCh <- cmd.Wait()
	}()

	m.mu.Lock()
	m.cmd = cmd
	m.exitCh = exitCh
	m.mu.Unlock()

	if err := m.waitEngineReady(ctx, exitCh); err != nil {
		m.stopCurrentProcess()
		return err
	}

	_ = os.Chmod(m.engineSocket, 0o600)

	m.mu.Lock()
	m.state = "ready"
	m.activeModel = filename
	m.targetModel = ""
	m.vramMode = vramMode
	m.lastError = ""
	m.mu.Unlock()

	fmt.Fprintf(os.Stderr, "[llama-engine] HAZIR | model=%s | backend=%s | socket=%s | log=KAPALI\n",
		filename, vramMode, m.engineSocket)
	return nil
}

func (m *manager) resolveComputeArgs(modelSizeBytes int64) (ngl string, fitArgs []string, mode string, summary string) {
	if m.manualNGL != "" {
		return m.manualNGL, nil, "manual(ngl=" + m.manualNGL + ")", "manuel GPU katman ayarı: " + m.manualNGL
	}
	if !engine.DetectNVIDIACUDA() {
		return "0", nil, "cpu", "NVIDIA CUDA bulunamadı -> CPU modu"
	}
	totMiB, freeMiB, ok := engine.QueryNVIDIAMemoryMiB()
	if !ok {
		return "auto", []string{"--fit", "on", "--fit-target", "1024"}, "nvidia-cuda-auto", "NVIDIA CUDA (otomatik VRAM koruma)"
	}

	plan := engine.PlanVRAMAllocation(modelSizeBytes, m.ctxSize, totMiB, freeMiB, m.vramMaxPercent)
	if plan.FitEnabled {
		fitArgs = []string{"--fit", "on", "--fit-target", strconv.FormatInt(plan.FitTargetMiB, 10)}
	} else {
		fitArgs = []string{"--fit", "off"}
	}
	return plan.NGPULayersArg, fitArgs, plan.Mode, plan.Summary
}

func (m *manager) waitEngineReady(ctx context.Context, exitCh <-chan error) error {
	ticker := time.NewTicker(200 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return fmt.Errorf("timed out waiting for llama-server health: %w", ctx.Err())
		case err := <-exitCh:
			if err != nil {
				return fmt.Errorf("llama-server exited prematurely: %w", err)
			}
			return errors.New("llama-server exited prematurely with code 0")
		case <-ticker.C:
			if _, err := os.Stat(m.engineSocket); err != nil {
				continue
			}
			reqCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
			req, _ := http.NewRequestWithContext(reqCtx, http.MethodGet, "http://engine.internal/health", nil)
			resp, err := m.healthClient.Do(req)
			cancel()
			if err == nil {
				_, _ = io.Copy(io.Discard, resp.Body)
				_ = resp.Body.Close()
				if resp.StatusCode == http.StatusOK {
					return nil
				}
			}
		}
	}
}

func (m *manager) stopCurrentProcess() {
	m.mu.Lock()
	cmd := m.cmd
	exitCh := m.exitCh
	m.cmd = nil
	m.exitCh = nil
	m.mu.Unlock()

	if cmd != nil && cmd.Process != nil {
		_ = cmd.Process.Signal(syscall.SIGTERM)
		select {
		case <-exitCh:
		case <-time.After(5 * time.Second):
			_ = cmd.Process.Kill()
			<-exitCh
		}
	}
	_ = os.Remove(m.engineSocket)
}

func writeCtrlErr(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]any{"error": msg, "code": code})
}

func envOr(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

func envInt(key string, fallback int) int {
	v := strings.TrimSpace(os.Getenv(key))
	if v == "" {
		return fallback
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return fallback
	}
	return n
}
