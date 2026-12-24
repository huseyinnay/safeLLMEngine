package server_test

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"safellm/internal/engine"
	"safellm/internal/gguf"
	"safellm/internal/netguard"
	"safellm/internal/server"
)

const mockLlamaServerSrc = `package main

import (
	"encoding/json"
	"flag"
	"io"
	"net"
	"net/http"
	"os"
	"strings"
)

func main() {
	model := flag.String("model", "", "")
	host := flag.String("host", "", "")
	ctxSize := flag.Int("ctx-size", 4096, "")
	ngl := flag.Int("n-gpu-layers", 0, "")
	noWebUI := flag.Bool("no-webui", false, "")
	logDisable := flag.Bool("log-disable", false, "")
	flag.Parse()

	_ = model
	_ = ctxSize
	_ = ngl
	if !*noWebUI || !*logDisable {
		os.Exit(3)
	}

	// Ensure no cloud tokens or proxy env vars leaked into the engine subprocess
	for _, kv := range os.Environ() {
		if strings.HasPrefix(kv, "AWS_") || strings.HasPrefix(kv, "HF_TOKEN=") || strings.HasPrefix(kv, "HTTPS_PROXY=") {
			os.Exit(4)
		}
	}

	_ = os.Remove(*host)
	ln, err := net.Listen("unix", *host)
	if err != nil {
		os.Exit(5)
	}
	defer ln.Close()

	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(` + "`" + `{"status":"ok"}` + "`" + `))
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var req map[string]any
		_ = json.Unmarshal(body, &req)
		w.Header().Set("Content-Type", "application/json")
		resp := map[string]any{
			"id":     "chatcmpl-local",
			"object": "chat.completion",
			"model":  *model,
			"choices": []map[string]any{
				{
					"index": 0,
					"message": map[string]any{
						"role":    "assistant",
						"content": "Tamamen yerel ve izole yanit.",
					},
				},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	})
	_ = http.Serve(ln, mux)
}
`

func TestEndToEndUnixSocketSupervisorAndServer(t *testing.T) {
	// Use /tmp with short path to stay comfortably within the 104-byte AF_UNIX path limit.
	shortBase, err := os.MkdirTemp("/tmp", "sllm-")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(shortBase)

	// 1. Build mock llama-server binary
	mockSrcPath := filepath.Join(shortBase, "mock_llama.go")
	mockBinPath := filepath.Join(shortBase, "mock-llama-server")
	if err := os.WriteFile(mockSrcPath, []byte(mockLlamaServerSrc), 0o600); err != nil {
		t.Fatal(err)
	}
	buildCmd := exec.Command("go", "build", "-o", mockBinPath, mockSrcPath)
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("building mock llama-server failed: %v\n%s", err, string(out))
	}
	if err := os.Chmod(mockBinPath, 0o700); err != nil {
		t.Fatal(err)
	}

	// 2. Inject fake secrets into parent environment and verify Lockdown scrubs them
	_ = os.Setenv("AWS_SECRET_ACCESS_KEY", "DO_NOT_LEAK")
	_ = os.Setenv("HTTPS_PROXY", "http://10.0.0.1:3128")
	netguard.LockdownGoRuntime()

	modelInfo := &gguf.ModelInfo{
		Path:          filepath.Join(shortBase, "dummy.gguf"),
		Version:       3,
		TensorCount:   128,
		Architecture:  "llama",
		Name:          "Test-Local-Model",
		ContextLength: 4096,
		SHA256:        strings.Repeat("b", 64),
	}

	_, _, netnsErr := netguard.ProbeNetNSCapability()
	audit, _ := netguard.InspectNetworkIsolation()
	allowUnisolated := netnsErr != nil && (audit == nil || !audit.AirGapped)

	sup, err := engine.NewSupervisor(engine.Config{
		BinaryPath:      mockBinPath,
		Model:           modelInfo,
		RuntimeDir:      filepath.Join(shortBase, "eng"),
		ContextSize:     4096,
		StartupTimeout:  10 * time.Second,
		AllowUnisolated: allowUnisolated,
	})
	if err != nil {
		t.Fatalf("NewSupervisor failed: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	if err := sup.Start(ctx); err != nil {
		t.Fatalf("sup.Start failed: %v", err)
	}
	defer sup.Stop()

	// Verify engine unix socket permissions are strictly 0600 (owner-only)
	engStat, err := os.Stat(sup.SocketPath())
	if err != nil {
		t.Fatalf("stat engine socket failed: %v", err)
	}
	if engStat.Mode().Perm() != 0o600 {
		t.Errorf("engine socket permissions = %#o, want 0600", engStat.Mode().Perm())
	}

	// 3. Start local API server over its own AF_UNIX socket with Bearer token protection
	apiSockPath := filepath.Join(shortBase, "api", "api.sock")
	ep, err := netguard.ValidateLocalEndpoint("unix://" + apiSockPath)
	if err != nil {
		t.Fatal(err)
	}

	const secretToken = "local-service-secret-token"
	srv, err := server.New(server.Config{
		Endpoint: ep,
		Engine:   sup,
		Model:    modelInfo,
		APIToken: secretToken,
	})
	if err != nil {
		t.Fatal(err)
	}

	go func() {
		_ = srv.Start()
	}()
	defer func() {
		shutCtx, c := context.WithTimeout(context.Background(), 3*time.Second)
		defer c()
		_ = srv.Shutdown(shutCtx)
	}()

	// Wait for API unix socket to appear
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(apiSockPath); err == nil {
			break
		}
		time.Sleep(30 * time.Millisecond)
	}

	apiStat, err := os.Stat(apiSockPath)
	if err != nil {
		t.Fatalf("api socket not created: %v", err)
	}
	if apiStat.Mode().Perm() != 0o600 {
		t.Errorf("api socket permissions = %#o, want 0600", apiStat.Mode().Perm())
	}

	unixClient := &http.Client{
		Transport: &http.Transport{
			DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
				var d net.Dialer
				return d.DialContext(ctx, "unix", apiSockPath)
			},
		},
	}

	// 4. Unauthorized call must return 401
	unauthResp, err := unixClient.Get("http://unix/v1/health")
	if err != nil {
		t.Fatalf("GET /v1/health failed: %v", err)
	}
	unauthResp.Body.Close()
	if unauthResp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("got status %d without token, want 401", unauthResp.StatusCode)
	}

	// 5. Authorized chat completion over AF_UNIX
	reqPayload := `{"messages":[{"role":"user","content":"Gizli finansal raporu ozetle"}]}`
	req, err := http.NewRequest(http.MethodPost, "http://unix/v1/chat/completions", bytes.NewBufferString(reqPayload))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer "+secretToken)
	req.Header.Set("Content-Type", "application/json")

	resp, err := unixClient.Do(req)
	if err != nil {
		t.Fatalf("POST /v1/chat/completions failed: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		raw, _ := io.ReadAll(resp.Body)
		t.Fatalf("got status %d: %s", resp.StatusCode, string(raw))
	}
	if cc := resp.Header.Get("Cache-Control"); !strings.Contains(cc, "no-store") {
		t.Errorf("missing Cache-Control: no-store header, got %q", cc)
	}

	var parsed map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&parsed); err != nil {
		t.Fatal(err)
	}
	rawJSON, _ := json.Marshal(parsed)
	if !strings.Contains(string(rawJSON), "Tamamen yerel ve izole yanit.") {
		t.Fatalf("unexpected completion payload: %s", fmt.Sprintf("%s", rawJSON))
	}
	if strings.Contains(string(rawJSON), shortBase) {
		t.Fatalf("local filesystem path leaked in response: %s", string(rawJSON))
	}
	if parsed["model"] != "Test-Local-Model" {
		t.Fatalf("expected masked model name Test-Local-Model, got %v", parsed["model"])
	}
}
