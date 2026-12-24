package engine

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"safellm/internal/netguard"
)

// IsolationSidecarUnix indicates the inference engine runs in a separate isolated container
// (e.g., Docker Compose network_mode:none or Kubernetes Sidecar Pod) reachable only via AF_UNIX.
const IsolationSidecarUnix netguard.IsolationMode = "sidecar-unix-socket"

// ExternalConfig configures connection to an already-isolated sidecar llama-server over AF_UNIX.
type ExternalConfig struct {
	SocketPath     string
	StartupTimeout time.Duration
}

// ExternalClient communicates with a separate llama-engine container strictly over AF_UNIX.
type ExternalClient struct {
	socketPath     string
	startupTimeout time.Duration
	client         *http.Client
}

// NewExternalClient validates the Unix socket path and creates a zero-egress AF_UNIX-only HTTP client.
func NewExternalClient(cfg ExternalConfig) (*ExternalClient, error) {
	raw := strings.TrimSpace(cfg.SocketPath)
	raw = strings.TrimPrefix(raw, "unix://")
	if raw == "" {
		return nil, errors.New("engine: external socket path cannot be empty")
	}
	absPath, err := filepath.Abs(filepath.Clean(raw))
	if err != nil {
		return nil, fmt.Errorf("engine: invalid external socket path: %w", err)
	}
	if len(absPath) > 104 {
		return nil, fmt.Errorf("engine: external socket path %q exceeds 104-byte AF_UNIX limit", absPath)
	}
	if cfg.StartupTimeout <= 0 {
		cfg.StartupTimeout = 90 * time.Second
	}

	// Hardcode transport dialer exclusively to the single AF_UNIX sidecar socket path.
	dialer := &net.Dialer{Timeout: 5 * time.Second}
	unixTransport := &http.Transport{
		DisableKeepAlives: false,
		MaxIdleConns:      16,
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			return dialer.DialContext(ctx, "unix", absPath)
		},
	}

	return &ExternalClient{
		socketPath:     absPath,
		startupTimeout: cfg.StartupTimeout,
		client: &http.Client{
			Transport: unixTransport,
		},
	}, nil
}

// WaitReady waits until the sidecar container creates the Unix socket and passes /health.
func (e *ExternalClient) WaitReady(ctx context.Context) error {
	waitCtx, cancel := context.WithTimeout(ctx, e.startupTimeout)
	defer cancel()

	ticker := time.NewTicker(200 * time.Millisecond)
	defer ticker.Stop()

	for {
		if _, err := os.Stat(e.socketPath); err == nil {
			if e.Ping(waitCtx) == nil {
				return nil
			}
		}
		select {
		case <-waitCtx.Done():
			return fmt.Errorf("engine: timed out waiting for sidecar unix socket %s: %w", e.socketPath, waitCtx.Err())
		case <-ticker.C:
		}
	}
}

// Ping checks /health on the sidecar inference container over AF_UNIX.
func (e *ExternalClient) Ping(ctx context.Context) error {
	reqCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, "http://safellm.internal/health", nil)
	if err != nil {
		return err
	}
	resp, err := e.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, resp.Body)

	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("sidecar engine health returned status %d", resp.StatusCode)
	}
	return nil
}

// Do forwards a sanitized request over AF_UNIX to the sidecar inference engine.
func (e *ExternalClient) Do(req *http.Request) (*http.Response, error) {
	return e.client.Do(req)
}

// IsolationMode reports sidecar Unix socket isolation.
func (e *ExternalClient) IsolationMode() netguard.IsolationMode {
	return IsolationSidecarUnix
}

// DetectNVIDIACUDA checks whether an NVIDIA CUDA device node (/dev/nvidia0) is present on Linux.
// Does not probe Intel or AMD GPUs; returns true only for NVIDIA CUDA, otherwise false (CPU fallback).
func DetectNVIDIACUDA() bool {
	_, err := os.Stat("/dev/nvidia0")
	return err == nil
}
