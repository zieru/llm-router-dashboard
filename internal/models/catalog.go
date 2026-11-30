package models

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	// T4VRAMLimitGB leaves headroom on a 15 GB Tesla T4 for CUDA runtime + 32768 context KV cache.
	T4VRAMLimitGB      = 14.2
	ContextOverheadGB  = 2.5
	DefaultCacheTTL    = 6 * time.Hour
	DefaultModelID     = "qwen3-vl-8b-uncensored"
	DefaultModelRepo   = "mradermacher/Qwen-3-VL-8B-Instruct-heretic-GGUF"
	DefaultModelGGUF   = "Qwen-3-VL-8B-Instruct-heretic.Q4_K_M.gguf"
	DefaultMMProjGGUF  = "Qwen-3-VL-8B-Instruct-heretic.mmproj-Q8_0.gguf"
)

// ModelOption represents a GGUF model candidate evaluated for Tesla T4 compatibility.
type ModelOption struct {
	ID         string  `json:"id"`
	Name       string  `json:"name"`
	Repo       string  `json:"repo"`
	GGUFFile   string  `json:"gguf_file"`
	GGUFURL    string  `json:"gguf_url"`
	MMProjFile string  `json:"mmproj_file,omitempty"`
	MMProjURL  string  `json:"mmproj_url,omitempty"`
	Quant      string  `json:"quant"`
	SizeBytes  int64   `json:"size_bytes"`
	EstVRAMGB  float64 `json:"est_vram_gb"`
	FitsT4     bool    `json:"fits_t4"`
	Flag       string  `json:"flag"`
	Vision     bool    `json:"vision"`
	Downloads  int64   `json:"downloads,omitempty"`
}

// Catalog holds cached Hugging Face GGUF models.
type Catalog struct {
	FetchedAt time.Time     `json:"fetched_at"`
	Models    []ModelOption `json:"models"`
}

// Manager fetches, flags, and caches Hugging Face GGUF models.
type Manager struct {
	mu        sync.Mutex
	cachePath string
	ttl       time.Duration
	hfBaseURL string
	httpCli   *http.Client
}

// NewManager creates a model catalog manager backed by cachePath.
func NewManager(cachePath string) *Manager {
	if cachePath == "" {
		cachePath = "models_cache.json"
	}
	return &Manager{
		cachePath: cachePath,
		ttl:       DefaultCacheTTL,
		hfBaseURL: "https://huggingface.co",
		httpCli:   &http.Client{Timeout: 20 * time.Second},
	}
}

// GetCatalog returns the cached catalog if fresh, or fetches from Hugging Face.
func (m *Manager) GetCatalog(ctx context.Context, forceRefresh bool) (Catalog, error) {
	m.mu.Lock()
	defer m.mu.Unlock()

	if !forceRefresh {
		if cached, ok := m.loadCache(); ok {
			if time.Since(cached.FetchedAt) < m.ttl && len(cached.Models) > 0 {
				return ensureBuiltins(cached), nil
			}
		}
	}

	cat, err := m.fetchFromHF(ctx)
	if err != nil {
		// Fall back to stale cache if HF is unreachable.
		if cached, ok := m.loadCache(); ok && len(cached.Models) > 0 {
			return ensureBuiltins(cached), nil
		}
		// Return at least the built-in models so dashboard still works offline.
		return Catalog{FetchedAt: time.Now().UTC(), Models: BuiltinModels()}, err
	}

	_ = m.saveCache(cat)
	return cat, nil
}

// FindByID looks up a model option in built-in models or the cached catalog.
func (m *Manager) FindByID(ctx context.Context, id string) (ModelOption, bool) {
	for _, opt := range BuiltinModels() {
		if opt.ID == id || opt.Name == id {
			return opt, true
		}
	}
	cat, err := m.GetCatalog(ctx, false)
	if err != nil && len(cat.Models) == 0 {
		return ModelOption{}, false
	}
	for _, opt := range cat.Models {
		if opt.ID == id || opt.Name == id {
			return opt, true
		}
	}
	return ModelOption{}, false
}

func makeTextModel(id, name, repo, ggufFile string, sizeBytes int64) ModelOption {
	opt := ModelOption{
		ID:        id,
		Name:      name,
		Repo:      repo,
		GGUFFile:  ggufFile,
		GGUFURL:   fmt.Sprintf("https://huggingface.co/%s/resolve/main/%s", repo, ggufFile),
		Quant:     "Q4_K_M",
		SizeBytes: sizeBytes,
		Vision:    false,
	}
	EvaluateT4(&opt)
	return opt
}

// BuiltinModels returns curated T4-compatible built-in models that are always
// included in the catalog regardless of Hugging Face search ranking or cache age.
func builtinBaseModels() []ModelOption {
	return []ModelOption{
		DefaultModelOption(),

		// DeepSeek-R1-Distill (Heretic / Abliterated)
		makeTextModel("deepseek-r1-distill-qwen-7b-heretic", "DeepSeek-R1-Distill-Qwen-7B-heretic (Q4_K_M, text-only)", "saidutta69/DeepSeek-R1-Distill-Qwen-7B-heretic", "DeepSeek-R1-Distill-Qwen-7B-heretic-Q4_K_M.gguf", 4_683_073_408),
		makeTextModel("deepseek-r1-distill-qwen-14b-heretic", "DeepSeek-R1-Distill-Qwen-14B-heretic (Q4_K_M, text-only)", "saidutta69/DeepSeek-R1-Distill-Qwen-14B-heretic", "DeepSeek-R1-Distill-Qwen-14B-heretic-Q4_K_M.gguf", 8_988_110_144),
		makeTextModel("deepseek-r1-distill-qwen-14b-abliterated", "DeepSeek-R1-Distill-Qwen-14B-abliterated (Q4_K_M, text-only)", "mradermacher/DeepSeek-R1-Distill-Qwen-14B-abliterated-GGUF", "DeepSeek-R1-Distill-Qwen-14B-abliterated.Q4_K_M.gguf", 8_988_110_880),

		// Kelas 14B (kualitas terbaik yang muat T4)
		makeTextModel("qwen2.5-14b-instruct-abliterated", "Qwen2.5-14B-Instruct-abliterated (Q4_K_M, text-only)", "mradermacher/Qwen2.5-14B-Instruct-abliterated-GGUF", "Qwen2.5-14B-Instruct-abliterated.Q4_K_M.gguf", 8_988_111_264),
		makeTextModel("qwen2.5-14b-instruct", "Qwen2.5-14B-Instruct (Q4_K_M, text-only)", "bartowski/Qwen2.5-14B-Instruct-GGUF", "Qwen2.5-14B-Instruct-Q4_K_M.gguf", 8_988_110_976),
		makeTextModel("qwen2.5-coder-14b-instruct-abliterated", "Qwen2.5-Coder-14B-Instruct-abliterated (Q4_K_M, text-only)", "mradermacher/Qwen2.5-Coder-14B-Instruct-abliterated-GGUF", "Qwen2.5-Coder-14B-Instruct-abliterated.Q4_K_M.gguf", 8_988_111_360),
		makeTextModel("qwen2.5-coder-14b-instruct", "Qwen2.5-Coder-14B-Instruct (Q4_K_M, text-only)", "bartowski/Qwen2.5-Coder-14B-Instruct-GGUF", "Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf", 8_988_111_072),
		makeTextModel("qwen3-14b-abliterated", "Qwen3-14B-abliterated (Q4_K_M, text-only)", "mradermacher/Qwen3-14B-abliterated-GGUF", "Qwen3-14B-abliterated.Q4_K_M.gguf", 9_001_753_408),
		makeTextModel("qwen3-14b", "Qwen3-14B (Q4_K_M, text-only)", "Qwen/Qwen3-14B-GGUF", "Qwen3-14B-Q4_K_M.gguf", 9_001_752_960),
		makeTextModel("phi-4-14b", "Phi-4-14B (Q4_K_M, text-only)", "bartowski/phi-4-GGUF", "phi-4-Q4_K_M.gguf", 9_053_114_816),

		// Kelas 7B-9B (lebih cepat, tetap mampu)
		makeTextModel("deepseek-r1-distill-llama-8b-heretic", "DeepSeek-R1-Distill-Llama-8B-heretic (Q4_K_M, text-only)", "saidutta69/DeepSeek-R1-Distill-Llama-8B-heretic", "DeepSeek-R1-Distill-Llama-8B-heretic-Q4_K_M.gguf", 4_920_736_608),
		makeTextModel("deepseek-r1-distill-llama-8b", "DeepSeek-R1-Distill-Llama-8B (Q4_K_M, text-only)", "bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF", "DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf", 4_920_736_608),
		makeTextModel("qwen2.5-7b-instruct-abliterated", "Qwen2.5-7B-Instruct-abliterated (Q4_K_M, text-only)", "mradermacher/Qwen2.5-7B-Instruct-abliterated-GGUF", "Qwen2.5-7B-Instruct-abliterated.Q4_K_M.gguf", 4_683_074_560),
		makeTextModel("qwen2.5-7b-instruct", "Qwen2.5-7B-Instruct (Q4_K_M, text-only)", "bartowski/Qwen2.5-7B-Instruct-GGUF", "Qwen2.5-7B-Instruct-Q4_K_M.gguf", 4_683_074_240),
		makeTextModel("mistral-7b-instruct-v0.3", "Mistral-7B-Instruct-v0.3 (Q4_K_M, text-only)", "bartowski/Mistral-7B-Instruct-v0.3-GGUF", "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf", 4_372_812_000),
		makeTextModel("gemma-2-9b-it", "Gemma-2-9B-IT (Q4_K_M, text-only)", "bartowski/gemma-2-9b-it-GGUF", "gemma-2-9b-it-Q4_K_M.gguf", 5_761_057_728),
		makeTextModel("llama-3.1-8b-instruct", "Llama-3.1-8B-Instruct (Q4_K_M, text-only)", "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf", 4_920_739_232),

		// Kelas kecil/cepat
		makeTextModel("deepseek-r1-distill-qwen-1.5b", "DeepSeek-R1-Distill-Qwen-1.5B (Q4_K_M, text-only)", "bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF", "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf", 1_117_320_800),
	}
}

// BuiltinModels returns curated T4-compatible built-in models (base + all verified 8B-class variants).
func BuiltinModels() []ModelOption {
	return append(builtinBaseModels(), Builtin8BVariants()...)
}

func ensureBuiltins(cat Catalog) Catalog {
	builtins := BuiltinModels()
	existingID := make(map[string]bool, len(cat.Models))
	existingRQ := make(map[string]bool, len(cat.Models))
	for _, m := range cat.Models {
		existingID[m.ID] = true
		existingRQ[strings.ToLower(m.Repo+":"+m.Quant)] = true
	}
	var missing []ModelOption
	for _, b := range builtins {
		if !existingID[b.ID] && !existingRQ[strings.ToLower(b.Repo+":"+b.Quant)] {
			missing = append(missing, b)
		}
	}
	if len(missing) > 0 {
		cat.Models = append(missing, cat.Models...)
	}
	return cat
}

// DefaultModelOption returns the default Qwen3-VL-8B uncensored model option.
func DefaultModelOption() ModelOption {
	size := int64(5_650_000_000) // ~4.9 GB Q4_K_M + ~752 MB mmproj Q8_0
	opt := ModelOption{
		ID:         DefaultModelID,
		Name:       "Qwen3-VL-8B-Instruct-heretic (Q4_K_M + mmproj)",
		Repo:       DefaultModelRepo,
		GGUFFile:   DefaultModelGGUF,
		GGUFURL:    fmt.Sprintf("https://huggingface.co/%s/resolve/main/%s", DefaultModelRepo, DefaultModelGGUF),
		MMProjFile: DefaultMMProjGGUF,
		MMProjURL:  fmt.Sprintf("https://huggingface.co/%s/resolve/main/%s", DefaultModelRepo, DefaultMMProjGGUF),
		Quant:      "Q4_K_M",
		SizeBytes:  size,
		Vision:     true,
	}
	EvaluateT4(&opt)
	return opt
}

// EvaluateT4 computes estimated VRAM (weights + 32768 context overhead) and sets FitsT4 + Flag.
func EvaluateT4(opt *ModelOption) {
	if opt.SizeBytes <= 0 {
		opt.EstVRAMGB = 0
		opt.FitsT4 = false
		opt.Flag = "tidak muat"
		return
	}
	gb := float64(opt.SizeBytes) / (1024 * 1024 * 1024)
	opt.EstVRAMGB = float64(int((gb+ContextOverheadGB)*10+0.5)) / 10
	opt.FitsT4 = opt.EstVRAMGB <= T4VRAMLimitGB
	if opt.FitsT4 {
		opt.Flag = "cocok T4"
	} else {
		opt.Flag = "tidak muat"
	}
}

type hfModelResp struct {
	ID        string `json:"id"`
	Downloads int64  `json:"downloads"`
	Siblings  []struct {
		RFilename string `json:"rfilename"`
		Size      int64  `json:"size"`
	} `json:"siblings"`
}

var quantRe = regexp.MustCompile(`(?i)(Q[2-8]_[0-9A-Z_]+|IQ[1-4]_[A-Z]+|F16|BF16)`)

func (m *Manager) fetchFromHF(ctx context.Context) (Catalog, error) {
	url := fmt.Sprintf("%s/api/models?filter=gguf&sort=downloads&direction=-1&limit=25&expand[]=siblings", strings.TrimRight(m.hfBaseURL, "/"))
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return Catalog{}, err
	}
	resp, err := m.httpCli.Do(req)
	if err != nil {
		return Catalog{}, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return Catalog{}, fmt.Errorf("huggingface API returned %d", resp.StatusCode)
	}

	var raw []hfModelResp
	if err := json.NewDecoder(resp.Body).Decode(&raw); err != nil {
		return Catalog{}, err
	}

	options := BuiltinModels()
	seen := make(map[string]bool, len(options)*2)
	for _, b := range options {
		seen[b.ID] = true
		seen[b.Repo+":"+b.Quant] = true
	}

	for _, repo := range raw {
		var mmprojFile string
		var mmprojSize int64
		for _, s := range repo.Siblings {
			lower := strings.ToLower(s.RFilename)
			if strings.Contains(lower, "mmproj") && strings.HasSuffix(lower, ".gguf") {
				if mmprojFile == "" || strings.Contains(lower, "q8_0") {
					mmprojFile = s.RFilename
					mmprojSize = s.Size
				}
			}
		}

		// Pick up to 2 representative GGUF quantizations per repo (prefer Q4_K_M / Q5_K_M / Q8_0).
		var candidates []ModelOption
		for _, s := range repo.Siblings {
			lower := strings.ToLower(s.RFilename)
			if !strings.HasSuffix(lower, ".gguf") || strings.Contains(lower, "mmproj") {
				continue
			}
			quant := extractQuant(s.RFilename)
			totalSize := s.Size + mmprojSize
			if totalSize <= 0 {
				// Estimate conservatively if HF omitted blob size on list endpoint.
				totalSize = estimateSizeFromName(s.RFilename, quant)
			}
			id := repo.ID + ":" + quant
			if seen[id] {
				continue
			}
			opt := ModelOption{
				ID:        id,
				Name:      fmt.Sprintf("%s (%s)", repo.ID, quant),
				Repo:      repo.ID,
				GGUFFile:  s.RFilename,
				GGUFURL:   fmt.Sprintf("%s/%s/resolve/main/%s", strings.TrimRight(m.hfBaseURL, "/"), repo.ID, s.RFilename),
				Quant:     quant,
				SizeBytes: totalSize,
				Downloads: repo.Downloads,
			}
			if mmprojFile != "" {
				opt.MMProjFile = mmprojFile
				opt.MMProjURL = fmt.Sprintf("%s/%s/resolve/main/%s", strings.TrimRight(m.hfBaseURL, "/"), repo.ID, mmprojFile)
				opt.Vision = true
			}
			EvaluateT4(&opt)
			candidates = append(candidates, opt)
		}

		sort.Slice(candidates, func(i, j int) bool {
			if candidates[i].FitsT4 != candidates[j].FitsT4 {
				return candidates[i].FitsT4
			}
			return quantPriority(candidates[i].Quant) < quantPriority(candidates[j].Quant)
		})
		for i, c := range candidates {
			if i >= 2 {
				break
			}
			seen[c.ID] = true
			options = append(options, c)
		}
	}

	return Catalog{
		FetchedAt: time.Now().UTC(),
		Models:    options,
	}, nil
}

func extractQuant(filename string) string {
	if m := quantRe.FindString(filename); m != "" {
		return strings.ToUpper(m)
	}
	return "GGUF"
}

func quantPriority(q string) int {
	switch q {
	case "Q4_K_M":
		return 1
	case "Q4_K_S":
		return 2
	case "Q5_K_M":
		return 3
	case "Q6_K":
		return 4
	case "Q8_0":
		return 5
	default:
		return 10
	}
}

func estimateSizeFromName(filename, quant string) int64 {
	lower := strings.ToLower(filename)
	var paramsB float64 = 7
	switch {
	case strings.Contains(lower, "70b") || strings.Contains(lower, "72b"):
		paramsB = 70
	case strings.Contains(lower, "32b") || strings.Contains(lower, "34b"):
		paramsB = 32
	case strings.Contains(lower, "14b"):
		paramsB = 14
	case strings.Contains(lower, "8b") || strings.Contains(lower, "9b"):
		paramsB = 8
	case strings.Contains(lower, "3b") || strings.Contains(lower, "4b"):
		paramsB = 4
	}
	bytesPerParam := 0.65 // ~Q4_K_M
	if strings.HasPrefix(quant, "Q8") {
		bytesPerParam = 1.1
	} else if strings.Contains(quant, "F16") {
		bytesPerParam = 2.0
	}
	return int64(paramsB * 1e9 * bytesPerParam)
}

func (m *Manager) loadCache() (Catalog, bool) {
	raw, err := os.ReadFile(m.cachePath)
	if err != nil {
		return Catalog{}, false
	}
	var cat Catalog
	if err := json.Unmarshal(raw, &cat); err != nil {
		return Catalog{}, false
	}
	return cat, true
}

func (m *Manager) saveCache(cat Catalog) error {
	dir := filepath.Dir(m.cachePath)
	if dir != "" && dir != "." {
		_ = os.MkdirAll(dir, 0o755)
	}
	encoded, err := json.MarshalIndent(cat, "", "  ")
	if err != nil {
		return err
	}
	tmp := m.cachePath + ".tmp"
	if err := os.WriteFile(tmp, encoded, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, m.cachePath)
}
