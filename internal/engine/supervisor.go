package engine

import (
	"bytes"
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"safellm/internal/gguf"
	"safellm/internal/netguard"
)

// Config defines strict isolation and runtime settings for the local llama.cpp engine.
type Config struct {
	BinaryPath      string
	BinarySHA256    string
	Model           *gguf.ModelInfo
	RuntimeDir      string
	ContextSize     int
	GPULayers       int // >=0 explicit layer count; <0 auto VRAM budget mode
	VRAMMaxPercent  int // Max GPU VRAM % before spilling to RAM (default 90)
	Threads         int
	StartupTimeout  time.Duration
	AllowUnisolated bool // Fail-closed when false (default): requires netns or air-gapped host
	ExtraArgs       []string
}

// Supervisor manages an isolated llama-server subprocess bound exclusively to a 0600 Unix Domain Socket.
type Supervisor struct {
	cfg           Config
	socketPath    string
	isolationMode netguard.IsolationMode
	client        *http.Client

	mu      sync.Mutex
	cmd     *exec.Cmd
	running bool
}

// NewSupervisor validates the engine binary and constructs an isolated engine supervisor.
func NewSupervisor(cfg Config) (*Supervisor, error) {
	if cfg.Model == nil || cfg.Model.Path == "" {
		return nil, errors.New("engine: verified GGUF model info is required")
	}
	if strings.TrimSpace(cfg.BinaryPath) == "" {
		return nil, errors.New("engine: llama-server binary path is required")
	}

	resolvedBin, err := validateExecutable(cfg.BinaryPath, cfg.BinarySHA256)
	if err != nil {
		return nil, err
	}
	cfg.BinaryPath = resolvedBin

	if cfg.ContextSize <= 0 {
		cfg.ContextSize = 4096
	}
	if cfg.StartupTimeout <= 0 {
		cfg.StartupTimeout = 60 * time.Second
	}
	if cfg.RuntimeDir == "" {
		cfg.RuntimeDir = filepath.Join(os.TempDir(), fmt.Sprintf("safellm-engine-%d", os.Getpid()))
	}

	absRuntimeDir, err := filepath.Abs(cfg.RuntimeDir)
	if err != nil {
		return nil, fmt.Errorf("engine: invalid runtime dir: %w", err)
	}
	cfg.RuntimeDir = absRuntimeDir
	sockPath := filepath.Join(absRuntimeDir, "engine.sock")
	if len(sockPath) > 104 {
		return nil, fmt.Errorf("engine: runtime socket path %q exceeds 104-byte unix socket limit; use a shorter --runtime-dir (e.g. /tmp/safellm)", sockPath)
	}

	// Hardcode transport dialer exclusively to the single AF_UNIX engine socket path.
	// It is structurally impossible for this client to dial TCP/UDP/IP or resolve DNS.
	dialer := &net.Dialer{Timeout: 5 * time.Second}
	unixTransport := &http.Transport{
		DisableKeepAlives: false,
		MaxIdleConns:      16,
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			return dialer.DialContext(ctx, "unix", sockPath)
		},
	}

	return &Supervisor{
		cfg:        cfg,
		socketPath: sockPath,
		client: &http.Client{
			Transport: unixTransport,
		},
	}, nil
}

// IsolationMode returns the active OS network isolation mechanism protecting the engine subprocess.
func (s *Supervisor) IsolationMode() netguard.IsolationMode {
	return s.isolationMode
}

// SocketPath returns the private AF_UNIX socket path used to talk to the engine.
func (s *Supervisor) SocketPath() string {
	return s.socketPath
}

// Start creates the 0700 runtime directory, enforces network namespace / air-gap isolation,
// spawns the inference engine on a private Unix Domain Socket, and waits until healthy.
func (s *Supervisor) Start(ctx context.Context) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.running {
		return errors.New("engine: supervisor already running")
	}

	if err := preparePrivateDir(s.cfg.RuntimeDir); err != nil {
		return err
	}
	_ = os.Remove(s.socketPath)

	mode, sysAttr, err := resolveIsolation(s.cfg.AllowUnisolated)
	if err != nil {
		return err
	}
	s.isolationMode = mode

	nglArg := strconv.Itoa(s.cfg.GPULayers)
	var fitArgs []string
	if s.cfg.GPULayers < 0 {
		if totMiB, freeMiB, ok := QueryNVIDIAMemoryMiB(); ok {
			plan := PlanVRAMAllocation(s.cfg.Model.SizeBytes, s.cfg.ContextSize, totMiB, freeMiB, s.cfg.VRAMMaxPercent)
			nglArg = plan.NGPULayersArg
			if plan.FitEnabled {
				fitArgs = []string{"--fit", "on", "--fit-target", strconv.FormatInt(plan.FitTargetMiB, 10)}
			} else {
				fitArgs = []string{"--fit", "off"}
			}
		} else {
			nglArg = "auto"
			fitArgs = []string{"--fit", "on", "--fit-target", "1024"}
		}
	}

	args := []string{
		"--model", s.cfg.Model.Path,
		"--host", s.socketPath,
		"--ctx-size", strconv.Itoa(s.cfg.ContextSize),
		"--n-gpu-layers", nglArg,
		"--no-webui",
		"--log-disable", // Never log prompts or completions inside llama-server
	}
	args = append(args, fitArgs...)
	if s.cfg.Threads > 0 {
		args = append(args, "--threads", strconv.Itoa(s.cfg.Threads))
	}
	args = append(args, s.cfg.ExtraArgs...)

	cmd := exec.Command(s.cfg.BinaryPath, args...)
	cmd.Dir = s.cfg.RuntimeDir
	cmd.Env = netguard.MinimalChildEnv(s.cfg.RuntimeDir)
	cmd.SysProcAttr = sysAttr
	// Discard stdout/stderr during inference so prompts or internal buffers never hit container logs.
	// Capture a small startup ring buffer only until health check succeeds, then wipe it.
	startupErrBuf := &cappedBuffer{limit: 4096}
	cmd.Stdout = io.Discard
	cmd.Stderr = startupErrBuf

	if err := cmd.Start(); err != nil {
		return fmt.Errorf("engine: failed starting isolated engine (%s): %w", mode, err)
	}

	exitCh := make(chan error, 1)
	go func() {
		exitCh <- cmd.Wait()
	}()

	readyCtx, cancel := context.WithTimeout(ctx, s.cfg.StartupTimeout)
	defer cancel()

	if err := s.waitUntilReady(readyCtx, exitCh); err != nil {
		_ = cmd.Process.Kill()
		diag := strings.TrimSpace(startupErrBuf.String())
		startupErrBuf.Wipe()
		if diag != "" {
			return fmt.Errorf("engine: startup failed (%w): %s", err, diag)
		}
		return fmt.Errorf("engine: startup failed: %w", err)
	}

	// Lock socket permissions to owner-only (0600) and wipe startup buffer.
	if err := os.Chmod(s.socketPath, 0o600); err != nil {
		_ = cmd.Process.Kill()
		return fmt.Errorf("engine: failed tightening socket permissions: %w", err)
	}
	startupErrBuf.Wipe()

	s.cmd = cmd
	s.running = true
	return nil
}

func (s *Supervisor) waitUntilReady(ctx context.Context, exitCh <-chan error) error {
	ticker := time.NewTicker(150 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return fmt.Errorf("timed out waiting for engine unix socket %s: %w", s.socketPath, ctx.Err())
		case err := <-exitCh:
			if err != nil {
				return fmt.Errorf("engine process exited prematurely: %w", err)
			}
			return errors.New("engine process exited prematurely with code 0")
		case <-ticker.C:
			if _, err := os.Stat(s.socketPath); err != nil {
				continue
			}
			if s.Ping(ctx) == nil {
				return nil
			}
		}
	}
}

// Ping queries the isolated engine's /health endpoint over the Unix Domain Socket.
func (s *Supervisor) Ping(ctx context.Context) error {
	reqCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, "http://safellm.internal/health", nil)
	if err != nil {
		return err
	}
	resp, err := s.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, resp.Body)

	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("engine health returned status %d", resp.StatusCode)
	}
	return nil
}

// Do forwards a pre-sanitized HTTP request over the private Unix Domain Socket to the engine.
func (s *Supervisor) Do(req *http.Request) (*http.Response, error) {
	return s.client.Do(req)
}

// Stop terminates the isolated subprocess and deletes the private Unix socket and runtime directory.
func (s *Supervisor) Stop() error {
	s.mu.Lock()
	defer s.mu.Unlock()

	var stopErr error
	if s.running && s.cmd != nil && s.cmd.Process != nil {
		_ = s.cmd.Process.Signal(syscall.SIGTERM)
		done := make(chan struct{})
		go func(p *os.Process) {
			_, _ = p.Wait()
			close(done)
		}(s.cmd.Process)

		select {
		case <-done:
		case <-time.After(3 * time.Second):
			_ = s.cmd.Process.Kill()
		}
		s.running = false
	}

	if err := os.Remove(s.socketPath); err != nil && !errors.Is(err, os.ErrNotExist) {
		stopErr = err
	}
	_ = os.RemoveAll(s.cfg.RuntimeDir)
	return stopErr
}

func resolveIsolation(allowUnisolated bool) (netguard.IsolationMode, *syscall.SysProcAttr, error) {
	mode, attr, err := netguard.ProbeNetNSCapability()
	if err == nil {
		return mode, attr, nil
	}

	// If kernel denies CLONE_NEWNET (e.g. unprivileged container with seccomp blocking clone),
	// check whether the container/VM itself is ALREADY completely air-gapped (--network=none).
	audit, auditErr := netguard.InspectNetworkIsolation()
	if auditErr == nil && audit.AirGapped {
		return netguard.IsolationHostAirGap, &syscall.SysProcAttr{Pdeathsig: syscall.SIGKILL}, nil
	}

	if allowUnisolated {
		return netguard.IsolationUnshared, &syscall.SysProcAttr{Pdeathsig: syscall.SIGKILL}, nil
	}

	return "", nil, fmt.Errorf(
		"engine: zero-egress isolation required but unavailable (%v) and host has active network interfaces; "+
			"run container with --network=none, systemd PrivateNetwork=yes, CAP_SYS_ADMIN, or enable unprivileged userns",
		err,
	)
}

func preparePrivateDir(dir string) error {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return fmt.Errorf("engine: cannot create runtime dir %q: %w", dir, err)
	}
	if err := os.Chmod(dir, 0o700); err != nil {
		return fmt.Errorf("engine: cannot chmod 0700 runtime dir %q: %w", dir, err)
	}
	return nil
}

func validateExecutable(binPath, expectedSHA256 string) (string, error) {
	lookedUp, err := exec.LookPath(binPath)
	if err != nil {
		return "", fmt.Errorf("engine: binary %q not found: %w", binPath, err)
	}
	resolved, err := filepath.EvalSymlinks(lookedUp)
	if err != nil {
		return "", fmt.Errorf("engine: cannot resolve binary symlink: %w", err)
	}
	abs, err := filepath.Abs(resolved)
	if err != nil {
		return "", err
	}
	st, err := os.Stat(abs)
	if err != nil {
		return "", err
	}
	if !st.Mode().IsRegular() {
		return "", fmt.Errorf("engine: binary %q is not a regular file", abs)
	}
	if st.Mode().Perm()&0o002 != 0 {
		return "", fmt.Errorf("engine: binary %q has insecure world-writable permissions %#o", abs, st.Mode().Perm())
	}

	if expectedSHA256 != "" {
		f, err := os.Open(abs)
		if err != nil {
			return "", err
		}
		defer f.Close()

		h := sha256.New()
		if _, err := io.Copy(h, f); err != nil {
			return "", err
		}
		got := hex.EncodeToString(h.Sum(nil))
		exp := strings.ToLower(strings.TrimSpace(expectedSHA256))
		if subtle.ConstantTimeCompare([]byte(got), []byte(exp)) != 1 {
			return "", fmt.Errorf("engine: binary SHA-256 mismatch (expected %s, got %s)", exp, got)
		}
	}
	return abs, nil
}

type cappedBuffer struct {
	mu    sync.Mutex
	buf   bytes.Buffer
	limit int
}

func (c *cappedBuffer) Write(p []byte) (int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	origLen := len(p)
	rem := c.limit - c.buf.Len()
	if rem > 0 {
		if len(p) > rem {
			p = p[:rem]
		}
		_, _ = c.buf.Write(p)
	}
	return origLen, nil
}

func (c *cappedBuffer) String() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.buf.String()
}

func (c *cappedBuffer) Wipe() {
	c.mu.Lock()
	defer c.mu.Unlock()
	b := c.buf.Bytes()
	for i := range b {
		b[i] = 0
	}
	c.buf.Reset()
}
