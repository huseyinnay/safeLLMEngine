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
	"sort"
	"strings"
	"sync"
	"time"

	"safellm/internal/engine"
	"safellm/internal/gguf"
	"safellm/internal/netguard"
)

// EngineClient abstracts the isolated Unix-socket inference engine for serving and testing.
type EngineClient interface {
	Do(req *http.Request) (*http.Response, error)
	Ping(ctx context.Context) error
	IsolationMode() netguard.IsolationMode
}

// ModelSwitcher is optionally implemented by sidecar engine clients that support hot model switching.
type ModelSwitcher interface {
	ControlStatus(ctx context.Context) (*engine.EngineControlStatus, error)
	SwitchModel(ctx context.Context, filename string) (*engine.EngineControlStatus, error)
}

// Config configures the local-only, zero-logging privacy API gateway.
type Config struct {
	Endpoint       *netguard.EndpointSpec
	Engine         EngineClient
	Model          *gguf.ModelInfo
	AllowedDir     string // Directory scanned for available .gguf models
	APIToken       string // Optional local bearer token for inter-service authentication
	MaxRequestSize int64  // Defaults to 4 MiB
	RequestTimeout time.Duration
}

// Server exposes a local-only (AF_UNIX or 127.0.0.1) inference API with zero prompt logging.
type Server struct {
	cfg           Config
	httpSrv       *http.Server
	listener      net.Listener
	modelMu       sync.RWMutex
	activeModel   *gguf.ModelInfo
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

	if cfg.AllowedDir == "" {
		cfg.AllowedDir = filepath.Dir(cfg.Model.Path)
	}

	s := &Server{
		cfg:           cfg,
		activeModel:   cfg.Model,
		rawPathJSON:   rawPathJSON,
		safeModelJSON: safeModelJSON,
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/health", s.withGuards(http.MethodGet, s.handleHealth))
	mux.HandleFunc("/v1/models", s.withGuards(http.MethodGet, s.handleModels))
	mux.HandleFunc("/v1/models/switch", s.withGuards(http.MethodPost, s.handleSwitchModel))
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

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	s.modelMu.RLock()
	curModel := s.activeModel
	s.modelMu.RUnlock()

	activeFilename := filepath.Base(curModel.Path)
	engineState := "ready"
	targetModel := ""
	vramMode := ""
	lastErr := ""
	canSwitch := false

	if sw, ok := s.cfg.Engine.(ModelSwitcher); ok {
		canSwitch = true
		if st, err := sw.ControlStatus(r.Context()); err == nil && st != nil {
			engineState = st.State
			if st.ActiveModel != "" {
				activeFilename = st.ActiveModel
			}
			targetModel = st.TargetModel
			vramMode = st.VRAMMode
			lastErr = st.Error
		}
	}

	type catalogModel struct {
		Filename     string `json:"filename"`
		Name         string `json:"name"`
		Architecture string `json:"architecture,omitempty"`
		SizeBytes    int64  `json:"size_bytes"`
		Active       bool   `json:"active"`
	}

	var models []catalogModel
	if entries, err := os.ReadDir(s.cfg.AllowedDir); err == nil {
		for _, ent := range entries {
			if ent.IsDir() || strings.ToLower(filepath.Ext(ent.Name())) != ".gguf" {
				continue
			}
			// Hide secondary shards (*-00002-of-00002.gguf); llama-server auto-loads them from shard 1.
			if gguf.IsSecondarySplitShard(ent.Name()) {
				continue
			}
			fullPath := filepath.Join(s.cfg.AllowedDir, ent.Name())
			info, vErr := gguf.InspectAndVerify(fullPath, gguf.VerifyOptions{
				AllowedDir:    s.cfg.AllowedDir,
				ComputeSHA256: false,
			})
			if vErr != nil {
				continue
			}
			displayName := info.Name
			if displayName == "" {
				displayName = gguf.DisplayModelName(ent.Name())
			}
			models = append(models, catalogModel{
				Filename:     ent.Name(),
				Name:         displayName,
				Architecture: info.Architecture,
				SizeBytes:    gguf.TotalModelSizeBytes(fullPath, info.SizeBytes),
				Active:       ent.Name() == activeFilename,
			})
		}
	}
	sort.Slice(models, func(i, j int) bool {
		return models[i].SizeBytes < models[j].SizeBytes
	})

	modelID := curModel.Name
	if modelID == "" {
		modelID = activeFilename
	}
	resp := map[string]any{
		"object":       "list",
		"engine_state": engineState,
		"active_model": activeFilename,
		"target_model": targetModel,
		"vram_mode":    vramMode,
		"error":        lastErr,
		"can_switch":   canSwitch,
		"models":       models,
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

func (s *Server) handleSwitchModel(w http.ResponseWriter, r *http.Request) {
	sw, ok := s.cfg.Engine.(ModelSwitcher)
	if !ok {
		writeJSONError(w, http.StatusNotImplemented, "model switching requires sidecar engined mode")
		return
	}

	r.Body = http.MaxBytesReader(w, r.Body, 4096)
	defer r.Body.Close()

	var body struct {
		Model string `json:"model"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeJSONError(w, http.StatusBadRequest, "request body must be valid JSON")
		return
	}
	filename := strings.TrimSpace(body.Model)
	if filename == "" || filepath.Base(filename) != filename || strings.Contains(filename, "..") || gguf.IsSecondarySplitShard(filename) {
		writeJSONError(w, http.StatusBadRequest, "invalid model filename")
		return
	}

	fullPath := filepath.Join(s.cfg.AllowedDir, filename)
	newInfo, err := gguf.InspectAndVerify(fullPath, gguf.VerifyOptions{
		AllowedDir:    s.cfg.AllowedDir,
		ComputeSHA256: false,
	})
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid or unauthorized GGUF model")
		return
	}

	st, err := sw.SwitchModel(r.Context(), filename)
	if err != nil {
		if strings.Contains(err.Error(), "HTTP 409") {
			writeJSONError(w, http.StatusConflict, "a model switch is already in progress")
			return
		}
		writeJSONError(w, http.StatusBadGateway, "failed requesting engine model switch")
		return
	}

	rawPathJSON, _ := json.Marshal(newInfo.Path)
	safeName := newInfo.Name
	if safeName == "" {
		safeName = filename
	}
	safeModelJSON, _ := json.Marshal(safeName)

	s.modelMu.Lock()
	s.activeModel = newInfo
	s.rawPathJSON = rawPathJSON
	s.safeModelJSON = safeModelJSON
	s.modelMu.Unlock()

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusAccepted)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"engine_state": st.State,
		"active_model": st.ActiveModel,
		"target_model": st.TargetModel,
		"vram_mode":    st.VRAMMode,
	})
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
	s.modelMu.RLock()
	rawPath := s.rawPathJSON
	safeModel := s.safeModelJSON
	s.modelMu.RUnlock()

	if len(rawPath) == 0 || len(safeModel) == 0 {
		return data
	}
	if !bytes.Contains(data, rawPath) {
		return data
	}
	return bytes.ReplaceAll(data, rawPath, safeModel)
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
