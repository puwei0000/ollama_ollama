package envconfig

import (
	"errors"
	"fmt"
	"log/slog"
	"math"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"
)

var ErrInvalidHostPort = errors.New("invalid port specified in OLLAMA_HOST")

// Debug returns true if the OLLAMA_DEBUG environment variable is set to a truthy value.
func Debug() bool {
	if s := getenv("OLLAMA_DEBUG"); s != "" {
		b, err := strconv.ParseBool(s)
		if err != nil {
			// non-empty value is truthy
			return true
		}

		return b
	}

	return false
}

// Host returns the scheme and host. Host can be configured via the OLLAMA_HOST environment variable.
// Default is scheme "http" and host "127.0.0.1:11434"
func Host() *url.URL {
	defaultPort := "11434"

	s := os.Getenv("OLLAMA_HOST")
	s = strings.TrimSpace(strings.Trim(strings.TrimSpace(s), "\"'"))
	scheme, hostport, ok := strings.Cut(s, "://")
	switch {
	case !ok:
		scheme, hostport = "http", s
	case scheme == "http":
		defaultPort = "80"
	case scheme == "https":
		defaultPort = "443"
	}

	// trim trailing slashes
	hostport = strings.TrimRight(hostport, "/")

	host, port, err := net.SplitHostPort(hostport)
	if err != nil {
		host, port = "127.0.0.1", defaultPort
		if ip := net.ParseIP(strings.Trim(hostport, "[]")); ip != nil {
			host = ip.String()
		} else if hostport != "" {
			host = hostport
		}
	}

	if n, err := strconv.ParseInt(port, 10, 32); err != nil || n > 65535 || n < 0 {
		return &url.URL{
			Scheme: scheme,
			Host:   net.JoinHostPort(host, defaultPort),
		}
	}

	return &url.URL{
		Scheme: scheme,
		Host:   net.JoinHostPort(host, port),
	}
}

// Origins returns a list of allowed origins. Origins can be configured via the OLLAMA_ORIGINS environment variable.
func Origins() (origins []string) {
	if s := getenv("OLLAMA_ORIGINS"); s != "" {
		origins = strings.Split(s, ",")
	}

	for _, origin := range []string{"localhost", "127.0.0.1", "0.0.0.0"} {
		origins = append(origins,
			fmt.Sprintf("http://%s", origin),
			fmt.Sprintf("https://%s", origin),
			fmt.Sprintf("http://%s", net.JoinHostPort(origin, "*")),
			fmt.Sprintf("https://%s", net.JoinHostPort(origin, "*")),
		)
	}

	origins = append(origins,
		"app://*",
		"file://*",
		"tauri://*",
	)

	return origins
}

// Models returns the path to the models directory. Models directory can be configured via the OLLAMA_MODELS environment variable.
// Default is $HOME/.ollama/models
func Models() string {
	if s, ok := os.LookupEnv("OLLAMA_MODELS"); ok {
		return s
	}

	home, err := os.UserHomeDir()
	if err != nil {
		panic(err)
	}

	return filepath.Join(home, ".ollama", "models")
}

// KeepAlive returns the duration that models stay loaded in memory. KeepAlive can be configured via the OLLAMA_KEEP_ALIVE environment variable.
// Negative values are treated as infinite. Zero is treated as no keep alive.
// Default is 5 minutes.
func KeepAlive() (keepAlive time.Duration) {
	keepAlive = 5 * time.Minute
	if s := os.Getenv("OLLAMA_KEEP_ALIVE"); s != "" {
		if d, err := time.ParseDuration(s); err == nil {
			keepAlive = d
		} else if n, err := strconv.ParseInt(s, 10, 64); err == nil {
			keepAlive = time.Duration(n) * time.Second
		}
	}

	if keepAlive < 0 {
		return time.Duration(math.MaxInt64)
	}

	return keepAlive
}

func Bool(k string) func() bool {
	return func() bool {
		if s := getenv(k); s != "" {
			b, err := strconv.ParseBool(s)
			if err != nil {
				return true
			}

			return b
		}

		return false
	}
}

var (
	// FlashAttention enables the experimental flash attention feature.
	FlashAttention = Bool("OLLAMA_FLASH_ATTENTION")
	// NoHistory disables readline history.
	NoHistory = Bool("OLLAMA_NOHISTORY")
	// NoPrune disables pruning of model blobs on startup.
	NoPrune = Bool("OLLAMA_NOPRUNE")
	// SchedSpread allows scheduling models across all GPUs.
	SchedSpread = Bool("OLLAMA_SCHED_SPREAD")
	// IntelGPU enables experimental Intel GPU detection.
	IntelGPU = Bool("OLLAMA_INTEL_GPU")
)

func String(s string) func() string {
	return func() string {
		return getenv(s)
	}
}

var (
	LLMLibrary = String("OLLAMA_LLM_LIBRARY")
	TmpDir     = String("OLLAMA_TMPDIR")

	CudaVisibleDevices    = String("CUDA_VISIBLE_DEVICES")
	HipVisibleDevices     = String("HIP_VISIBLE_DEVICES")
	RocrVisibleDevices    = String("ROCR_VISIBLE_DEVICES")
	GpuDeviceOrdinal      = String("GPU_DEVICE_ORDINAL")
	HsaOverrideGfxVersion = String("HSA_OVERRIDE_GFX_VERSION")
)

func RunnersDir() (p string) {
	if p := getenv("OLLAMA_RUNNERS_DIR"); p != "" {
		return p
	}

	if runtime.GOOS != "windows" {
		return
	}

	defer func() {
		if p == "" {
			slog.Error("unable to locate llm runner directory. Set OLLAMA_RUNNERS_DIR to the location of 'ollama_runners'")
		}
	}()

	// On Windows we do not carry the payloads inside the main executable
	exe, err := os.Executable()
	if err != nil {
		return
	}

	cwd, err := os.Getwd()
	if err != nil {
		return
	}

	var paths []string
	for _, root := range []string{filepath.Dir(exe), cwd} {
		paths = append(paths,
			root,
			filepath.Join(root, "windows-"+runtime.GOARCH),
			filepath.Join(root, "dist", "windows-"+runtime.GOARCH),
		)
	}

	// Try a few variations to improve developer experience when building from source in the local tree
	for _, path := range paths {
		candidate := filepath.Join(path, "ollama_runners")
		if _, err := os.Stat(candidate); err == nil {
			p = candidate
			break
		}
	}

	return p
}

func Int(k string, n int) func() int {
	return func() int {
		if s := getenv(k); s != "" {
			if n, err := strconv.ParseInt(s, 10, 64); err == nil && n >= 0 {
				return int(n)
			}
		}

		return n
	}
}

var (
	NumParallel = Int("OLLAMA_NUM_PARALLEL", 0)
	MaxRunners  = Int("OLLAMA_MAX_LOADED_MODELS", 0)
	MaxQueue    = Int("OLLAMA_MAX_QUEUE", 512)
)

// MaxVRAM sets a maximum VRAM override in bytes. MaxVRAM can be configured via the OLLAMA_MAX_VRAM environment variable.
func MaxVRAM() uint64 {
	if s := getenv("OLLAMA_MAX_VRAM"); s != "" {
		if n, err := strconv.ParseUint(s, 10, 64); err == nil {
			return n
		}
	}

	return 0
}

type envVar struct {
	Name  string
	Desc  string
	Value any
}

func (e envVar) String() string {
	return fmt.Sprintf("%s:%v", e.Name, e.Value)
}

func Vars() []envVar {
	s := []envVar{
		{"OLLAMA_DEBUG", "Show additional debug information (e.g. OLLAMA_DEBUG=1)", Debug()},
		{"OLLAMA_FLASH_ATTENTION", "Enabled flash attention", FlashAttention()},
		{"OLLAMA_HOST", "IP Address for the ollama server (default 127.0.0.1:11434)", Host()},
		{"OLLAMA_KEEP_ALIVE", `The duration that models stay loaded in memory (default "5m")`, KeepAlive()},
		{"OLLAMA_LLM_LIBRARY", "Set LLM library to bypass autodetection", LLMLibrary()},
		{"OLLAMA_MAX_LOADED_MODELS", "Maximum number of loaded models per GPU", MaxRunners()},
		{"OLLAMA_MAX_QUEUE", "Maximum number of queued requests", MaxQueue()},
		{"OLLAMA_MAX_VRAM", "Maximum VRAM", MaxVRAM()},
		{"OLLAMA_MODELS", "The path to the models directory", Models()},
		{"OLLAMA_NOHISTORY", "Do not preserve readline history", NoHistory()},
		{"OLLAMA_NOPRUNE", "Do not prune model blobs on startup", NoPrune()},
		{"OLLAMA_NUM_PARALLEL", "Maximum number of parallel requests", NumParallel()},
		{"OLLAMA_ORIGINS", "A comma separated list of allowed origins", Origins()},
		{"OLLAMA_RUNNERS_DIR", "Location for runners", RunnersDir()},
		{"OLLAMA_SCHED_SPREAD", "Always schedule model across all GPUs", SchedSpread()},
		{"OLLAMA_TMPDIR", "Location for temporary files", TmpDir()},
	}

	if runtime.GOOS == "windows" {
		s = append(s,
			envVar{"CUDA_VISIBLE_DEVICES", "Set which NVIDIA devices are visible", CudaVisibleDevices()},
			envVar{"HIP_VISIBLE_DEVICES", "Set which AMD devices are visible", HipVisibleDevices()},
			envVar{"ROCR_VISIBLE_DEVICES", "Set which AMD devices are visible", RocrVisibleDevices()},
			envVar{"GPU_DEVICE_ORDINAL", "Set which AMD devices are visible", GpuDeviceOrdinal()},
			envVar{"HSA_OVERRIDE_GFX_VERSION", "Override the gfx used for all detected AMD GPUs", HsaOverrideGfxVersion()},
			envVar{"OLLAMA_INTEL_GPU", "Enable experimental Intel GPU detection", IntelGPU()},
		)
	}

	return s
}

func Describe(s ...string) map[string]string {
	m := make(map[string]string)
	vars := Vars()
	for _, k := range s {
		if i := slices.IndexFunc(vars, func(e envVar) bool { return e.Name == k }); i != -1 {
			m[k] = vars[i].Desc
		}
	}

	return m
}

// getenv returns an environment variable stripped of leading and trailing quotes or spaces
func getenv(key string) string {
	return strings.TrimSpace(strings.Trim(os.Getenv(key), "\"'"))
}
