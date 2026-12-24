package engine

import (
	"context"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestExternalClient_SidecarUnixSocket(t *testing.T) {
	shortDir, err := os.MkdirTemp("/tmp", "sllm-ext-")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(shortDir)

	sockPath := filepath.Join(shortDir, "engine.sock")

	// Start a delayed sidecar Unix socket server to verify WaitReady polling.
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"status":"ok"}`))
	})
	srv := &http.Server{Handler: mux}

	go func() {
		time.Sleep(150 * time.Millisecond)
		ln, err := net.Listen("unix", sockPath)
		if err != nil {
			return
		}
		_ = os.Chmod(sockPath, 0o600)
		_ = srv.Serve(ln)
	}()
	defer srv.Close()

	client, err := NewExternalClient(ExternalConfig{
		SocketPath:     "unix://" + sockPath,
		StartupTimeout: 3 * time.Second,
	})
	if err != nil {
		t.Fatalf("NewExternalClient failed: %v", err)
	}

	if err := client.WaitReady(context.Background()); err != nil {
		t.Fatalf("WaitReady failed: %v", err)
	}
	if client.IsolationMode() != IsolationSidecarUnix {
		t.Fatalf("got isolation %q, want %q", client.IsolationMode(), IsolationSidecarUnix)
	}
}
