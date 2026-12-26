package server

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"safellm/internal/gguf"
	"safellm/internal/netguard"
)

// EngineClient abstracts the isolated Unix-socket inference engine for serving and testing.
type EngineClient interface {
	Do(req *http.Request) (*http.Response, error)
	Ping(ctx context.Context) error
	IsolationMode() netguard.IsolationMode
}

// Config configures the local-only, zero-logging privacy API gateway.
type Config struct {
	Endpoint       *netguard.EndpointSpec
	Engine         EngineClient
	Model          *gguf.ModelInfo
	APIToken       string // Optional local bearer token for inter-service authentication
	MaxRequestSize int64  // Defaults to 4 MiB
	RequestTimeout time.Duration
}

// Server exposes a local-only (AF_UNIX or 127.0.0.1) inference API with zero prompt logging.
type Server struct {
	cfg           Config
	httpSrv       *http.Server
	listener      net.Listener
	rawPathJSON   []byte // JSON-encoded local model filesystem path to scrub from upstream responses
	safeModelJSON []byte // JSON-encoded logical model name replacement
}

// New creates a new zero-egress local API server after verifying endpoint restrictions.
func New(cfg Config) (*Server, error) {
	if cfg.Endpoint == nil {
		return nil, errors.New("server: validated local endpoint is required")
	}
	if cfg.Engine == nil {
		return nil, errors.New("server: isolated engine client is required")
	}
	if cfg.Model == nil {
		return nil, errors.New("server: model metadata is required")
	}
	if cfg.MaxRequestSize <= 0 {
		cfg.MaxRequestSize = 4 * 1024 * 1024 // 4 MiB
	}
	if cfg.RequestTimeout <= 0 {
		cfg.RequestTimeout = 5 * time.Minute
	}

	rawPathJSON, _ := json.Marshal(cfg.Model.Path)
	safeName := cfg.Model.Name
	if safeName == "" {
		safeName = filepath.Base(cfg.Model.Path)
	}
	safeModelJSON, _ := json.Marshal(safeName)

	s := &Server{
		cfg:           cfg,
		rawPathJSON:   rawPathJSON,
		safeModelJSON: safeModelJSON,
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/health", s.withGuards(http.MethodGet, s.handleHealth))
	mux.HandleFunc("/v1/models", s.withGuards(http.MethodGet, s.handleModels))
	mux.HandleFunc("/v1/chat/completions", s.withGuards(http.MethodPost, s.makeProxyHandler("/v1/chat/completions")))
	mux.HandleFunc("/v1/completions", s.withGuards(http.MethodPost, s.makeProxyHandler("/v1/completions")))
	mux.HandleFunc("/v1/embeddings", s.withGuards(http.MethodPost, s.makeProxyHandler("/v1/embeddings")))

	s.httpSrv = &http.Server{
		Handler:           mux,
		ReadHeaderTimeout: 5 * time.Second,
		IdleTimeout:       60 * time.Second,
		// Truly discard internal net/http error logs so malformed payloads never leak prompt text to stderr.
		ErrorLog: log.New(io.Discard, "", 0),
	}
	return s, nil
}

// Start binds the Unix socket (0600 inside 0700 dir) or loopback TCP socket and serves requests.
func (s *Server) Start() error {
	ep := s.cfg.Endpoint
	if ep.Network == "unix" {
		parent := filepath.Dir(ep.Address)
		if err := os.MkdirAll(parent, 0o700); err != nil {
			return fmt.Errorf("server: failed creating socket directory %q: %w", parent, err)
		}
		if err := os.Chmod(parent, 0o700); err != nil {
			return fmt.Errorf("server: failed setting 0700 on %q: %w", parent, err)
		}
		_ = os.Remove(ep.Address)
	}

	ln, err := net.Listen(ep.Network, ep.Address)
	if err != nil {
		return fmt.Errorf("server: listen failed on %s://%s: %w", ep.Network, ep.Address, err)
	}

	if ep.Network == "unix" {
		if err := os.Chmod(ep.Address, 0o600); err != nil {
			_ = ln.Close()
			return fmt.Errorf("server: failed setting 0600 on unix socket: %w", err)
		}
	}

	s.listener = ln
	err = s.httpSrv.Serve(ln)
	if errors.Is(err, http.ErrServerClosed) {
		return nil
	}
	return err
}

// Addr returns the active listener address.
func (s *Server) Addr() string {
	if s.listener != nil {
		return s.listener.Addr().String()
	}
	return s.cfg.Endpoint.Address
}

// Shutdown gracefully drains connections and removes any Unix socket file.
func (s *Server) Shutdown(ctx context.Context) error {
	err := s.httpSrv.Shutdown(ctx)
	if s.cfg.Endpoint.Network == "unix" {
		_ = os.Remove(s.cfg.Endpoint.Address)
	}
	return err
}

func (s *Server) withGuards(method string, next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store, no-cache, must-revalidate, private")
		w.Header().Set("Pragma", "no-cache")
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("X-Frame-Options", "DENY")

		if r.Method != method {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}

		if s.cfg.APIToken != "" {
			auth := r.Header.Get("Authorization")
			const prefix = "Bearer "
			if !strings.HasPrefix(auth, prefix) {
				writeJSONError(w, http.StatusUnauthorized, "unauthorized")
				return
			}
			got := strings.TrimPrefix(auth, prefix)
			if subtle.ConstantTimeCompare([]byte(got), []byte(s.cfg.APIToken)) != 1 {
				writeJSONError(w, http.StatusUnauthorized, "unauthorized")
				return
			}
		}

		next(w, r)
	}
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	engineHealthy := s.cfg.Engine.Ping(r.Context()) == nil
	audit, _ := netguard.InspectNetworkIsolation()

	status := http.StatusOK
	state := "ok"
	if !engineHealthy {
		status = http.StatusServiceUnavailable
		state = "engine_unavailable"
	}

	resp := map[string]any{
		"status":          state,
		"zero_egress":     true,
		"prompt_logging":  "disabled",
		"listen_network":  s.cfg.Endpoint.Network,
		"engine_isolation": s.cfg.Engine.IsolationMode(),
		"host_air_gapped": audit != nil && audit.AirGapped,
		"model": map[string]any{
			"name":           s.cfg.Model.Name,
			"architecture":   s.cfg.Model.Architecture,
			"gguf_version":   s.cfg.Model.Version,
			"context_length": s.cfg.Model.ContextLength,
			"sha256":         s.cfg.Model.SHA256,
		},
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(resp)
}

func (s *Server) handleModels(w http.ResponseWriter, _ *http.Request) {
	modelID := s.cfg.Model.Name
	if modelID == "" {
		modelID = filepath.Base(s.cfg.Model.Path)
	}
	resp := map[string]any{
		"object": "list",
		"data": []map[string]any{
			{
				"id":       modelID,
				"object":   "model",
				"owned_by": "local-airgapped",
			},
		},
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(resp)
}

func (s *Server) makeProxyHandler(upstreamPath string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		r.Body = http.MaxBytesReader(w, r.Body, s.cfg.MaxRequestSize)
		defer r.Body.Close()

		payload, err := io.ReadAll(r.Body)
		if err != nil {
			writeJSONError(w, http.StatusRequestEntityTooLarge, "request payload invalid or exceeds size limit")
			return
		}
		defer wipeBytes(payload)

		if !json.Valid(payload) {
			writeJSONError(w, http.StatusBadRequest, "request body must be valid JSON")
			return
		}

		ctx, cancel := context.WithTimeout(r.Context(), s.cfg.RequestTimeout)
		defer cancel()

		upReq, err := http.NewRequestWithContext(
			ctx,
			http.MethodPost,
			"http://safellm.internal"+upstreamPath,
			bytes.NewReader(payload),
		)
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "internal request construction failed")
			return
		}
		upReq.ContentLength = int64(len(payload))
		// Forward ONLY strictly safe headers; strip cookies, user-agents, X-Forwarded-For, etc.
		upReq.Header.Set("Content-Type", "application/json")
		if accept := r.Header.Get("Accept"); accept == "text/event-stream" {
			upReq.Header.Set("Accept", "text/event-stream")
		}

		resp, err := s.cfg.Engine.Do(upReq)
		if err != nil {
			// Generic error message so prompt snippets or internal paths never leak.
			writeJSONError(w, http.StatusBadGateway, "local inference engine unreachable")
			return
		}
		defer resp.Body.Close()

		ct := resp.Header.Get("Content-Type")
		if ct != "" {
			w.Header().Set("Content-Type", ct)
		} else {
			w.Header().Set("Content-Type", "application/json")
		}
		w.WriteHeader(resp.StatusCode)

		// Stream response chunks (supports SSE stream:true), scrub local filesystem paths,
		// and zero temporary buffers after completion.
		flusher, canFlush := w.(http.Flusher)
		isStream := strings.Contains(ct, "text/event-stream")
		if !isStream {
			respBody, readErr := io.ReadAll(io.LimitReader(resp.Body, 16*1024*1024))
			if readErr != nil {
				return
			}
			defer wipeBytes(respBody)
			sanitized := s.maskModelPath(respBody)
			defer wipeBytes(sanitized)
			_, _ = w.Write(sanitized)
			return
		}

		buf := make([]byte, 8*1024)
		defer wipeBytes(buf)
		for {
			n, readErr := resp.Body.Read(buf)
			if n > 0 {
				chunk := s.maskModelPath(buf[:n])
				if _, writeErr := w.Write(chunk); writeErr != nil {
					return
				}
				if canFlush {
					flusher.Flush()
				}
			}
			if readErr != nil {
				return
			}
		}
	}
}

func (s *Server) maskModelPath(data []byte) []byte {
	if len(s.rawPathJSON) == 0 || len(s.safeModelJSON) == 0 {
		return data
	}
	if !bytes.Contains(data, s.rawPathJSON) {
		return data
	}
	return bytes.ReplaceAll(data, s.rawPathJSON, s.safeModelJSON)
}

func wipeBytes(b []byte) {
	for i := range b {
		b[i] = 0
	}
}

func writeJSONError(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]any{
			"message": msg,
			"code":    code,
		},
	})
}
