package netguard

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
)

// ErrEgressBlocked is returned whenever any code attempts an outbound network or DNS connection.
var ErrEgressBlocked = errors.New("netguard: outbound network and DNS access is strictly prohibited (zero-egress policy)")

// EndpointSpec describes a validated local-only listener address.
type EndpointSpec struct {
	Network string // "unix" or "tcp"
	Address string // filesystem path or "127.0.0.1:port" / "[::1]:port"
}

// BlockedEnvPrefixes lists environment variables scrubbed to eliminate proxy/telemetry/cloud leaks.
var BlockedEnvPrefixes = []string{
	"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "FTP_PROXY", "NO_PROXY",
	"http_proxy", "https_proxy", "all_proxy", "ftp_proxy", "no_proxy",
	"HF_TOKEN", "HUGGING_FACE", "HF_HUB",
	"OPENAI_", "ANTHROPIC_", "GEMINI_",
	"AWS_", "GOOGLE_APPLICATION_CREDENTIALS", "AZURE_",
	"OTEL_", "SENTRY_", "TELEMETRY", " DO_NOT_TRACK",
	"CURL_", "SSL_CERT_",
}

type blockedTransport struct{}

func (blockedTransport) RoundTrip(*http.Request) (*http.Response, error) {
	return nil, ErrEgressBlocked
}

// BlockAllDial unconditionally denies network dials (used to disable DNS and default HTTP transports).
func BlockAllDial(_ context.Context, network, address string) (net.Conn, error) {
	return nil, fmt.Errorf("%w: blocked dial to %s://%s", ErrEgressBlocked, network, address)
}

// LockdownGoRuntime disables Go's global HTTP client/transport, disables DNS resolution,
// and scrubs sensitive/proxy environment variables from the process.
func LockdownGoRuntime() {
	http.DefaultTransport = blockedTransport{}
	http.DefaultClient = &http.Client{
		Transport: blockedTransport{},
	}
	net.DefaultResolver = &net.Resolver{
		PreferGo: true,
		Dial:     BlockAllDial,
	}
	SanitizeProcessEnv()
}

// SanitizeProcessEnv removes proxy, cloud token, and telemetry variables from the current process.
func SanitizeProcessEnv() {
	for _, kv := range os.Environ() {
		key, _, _ := strings.Cut(kv, "=")
		for _, prefix := range BlockedEnvPrefixes {
			p := strings.TrimSpace(prefix)
			if key == p || strings.HasPrefix(key, p) {
				_ = os.Unsetenv(key)
				break
			}
		}
	}
	// Explicitly signal offline/no-telemetry flags recognized by common runtimes.
	_ = os.Setenv("DO_NOT_TRACK", "1")
	_ = os.Setenv("HF_HUB_OFFLINE", "1")
	_ = os.Setenv("TRANSFORMERS_OFFLINE", "1")
}

// MinimalChildEnv constructs a strict allowlist environment for the isolated LLM subprocess.
// No cloud credentials, SSH sockets, or proxy variables are inherited.
func MinimalChildEnv(runtimeTmpDir string) []string {
	allowedKeys := []string{
		"PATH",
		"LD_LIBRARY_PATH",
		"CUDA_VISIBLE_DEVICES",
		"HIP_VISIBLE_DEVICES",
		"ROCR_VISIBLE_DEVICES",
		"GGML_VK_VISIBLE_DEVICES",
		"OMP_NUM_THREADS",
	}
	env := []string{
		"HOME=/nonexistent",
		"TMPDIR=" + runtimeTmpDir,
		"DO_NOT_TRACK=1",
		"NO_COLOR=1",
		"LC_ALL=C.UTF-8",
	}
	for _, k := range allowedKeys {
		if v, ok := os.LookupEnv(k); ok && v != "" {
			env = append(env, k+"="+v)
		}
	}
	return env
}

// ValidateLocalEndpoint enforces that the API server can ONLY bind to a Unix Domain Socket
// or an explicit loopback IP literal (127.0.0.1 / ::1). Wildcards (0.0.0.0, ::) and LAN/VPC IPs are rejected.
func ValidateLocalEndpoint(listen string) (*EndpointSpec, error) {
	raw := strings.TrimSpace(listen)
	if raw == "" {
		return nil, errors.New("netguard: listen endpoint cannot be empty")
	}

	if strings.HasPrefix(raw, "unix://") {
		sockPath := strings.TrimPrefix(raw, "unix://")
		return validateUnixPath(sockPath)
	}
	if strings.HasPrefix(raw, "/") || strings.HasSuffix(raw, ".sock") {
		return validateUnixPath(raw)
	}

	host, port, err := net.SplitHostPort(raw)
	if err != nil {
		return nil, fmt.Errorf("netguard: invalid listen address %q: %w", raw, err)
	}
	if port == "" || port == "0" {
		return nil, fmt.Errorf("netguard: explicit TCP port required in %q", raw)
	}

	// Reject hostnames like "localhost" that could resolve unexpectedly via modified /etc/hosts;
	// require strict IP literals 127.0.0.1 or ::1.
	ip := net.ParseIP(host)
	if ip == nil {
		return nil, fmt.Errorf("netguard: hostname %q not allowed; use unix:///path.sock or literal 127.0.0.1:<port>", host)
	}
	if ip.IsUnspecified() {
		return nil, fmt.Errorf("netguard: wildcard bind %q is forbidden (exposes LLM outside host)", host)
	}
	if !ip.IsLoopback() {
		return nil, fmt.Errorf("netguard: non-loopback IP %q is forbidden (only 127.0.0.1 or ::1 allowed)", host)
	}

	return &EndpointSpec{
		Network: "tcp",
		Address: net.JoinHostPort(ip.String(), port),
	}, nil
}

func validateUnixPath(p string) (*EndpointSpec, error) {
	clean := filepath.Clean(strings.TrimSpace(p))
	if clean == "" || clean == "." || clean == "/" {
		return nil, fmt.Errorf("netguard: invalid unix socket path %q", p)
	}
	abs, err := filepath.Abs(clean)
	if err != nil {
		return nil, fmt.Errorf("netguard: cannot resolve unix socket path: %w", err)
	}
	if len(abs) > 104 {
		// Linux sockaddr_un sun_path is 108 bytes max.
		return nil, fmt.Errorf("netguard: unix socket path %q exceeds 104-byte kernel limit", abs)
	}
	return &EndpointSpec{
		Network: "unix",
		Address: abs,
	}, nil
}

// RouteAudit summarizes zero-packet inspection of the host/container network stack.
type RouteAudit struct {
	AirGapped          bool     `json:"air_gapped"`
	HasDefaultRoute    bool     `json:"has_default_route"`
	ExternalInterfaces []string `json:"external_interfaces,omitempty"`
}

// InspectNetworkIsolation checks whether the current network namespace has any non-loopback
// active interfaces or a default gateway WITHOUT transmitting a single network packet.
func InspectNetworkIsolation() (*RouteAudit, error) {
	audit := &RouteAudit{}

	ifaces, err := net.Interfaces()
	if err != nil {
		return nil, fmt.Errorf("netguard: failed listing interfaces: %w", err)
	}
	for _, iface := range ifaces {
		if iface.Flags&net.FlagUp == 0 {
			continue
		}
		if iface.Flags&net.FlagLoopback != 0 {
			continue
		}
		audit.ExternalInterfaces = append(audit.ExternalInterfaces, iface.Name)
	}

	hasDefRoute, err := hasProcDefaultRoute("/proc/net/route")
	if err == nil && hasDefRoute {
		audit.HasDefaultRoute = true
	}

	audit.AirGapped = len(audit.ExternalInterfaces) == 0 && !audit.HasDefaultRoute
	return audit, nil
}

func hasProcDefaultRoute(procRoutePath string) (bool, error) {
	f, err := os.Open(procRoutePath)
	if err != nil {
		return false, err
	}
	defer f.Close()

	scanner := bufio.NewScanner(f)
	lineNum := 0
	for scanner.Scan() {
		lineNum++
		if lineNum == 1 {
			continue // header line
		}
		fields := strings.Fields(scanner.Text())
		if len(fields) >= 2 && fields[1] == "00000000" {
			return true, nil
		}
	}
	return false, scanner.Err()
}
