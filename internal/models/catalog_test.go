package models

import (
	"context"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"sync/atomic"
	"testing"
)

func TestCatalog_FlaggingAndCache(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`[
			{
				"id": "bartowski/Llama-3.1-8B-Instruct-GGUF",
				"downloads": 10000,
				"siblings": [
					{"rfilename": "Llama-3.1-8B-Instruct-Q4_K_M.gguf", "size": 4920000000}
				]
			},
			{
				"id": "bartowski/Llama-3.3-70B-Instruct-GGUF",
				"downloads": 5000,
				"siblings": [
					{"rfilename": "Llama-3.3-70B-Instruct-Q4_K_M.gguf", "size": 42000000000}
				]
			}
		]`))
	}))
	defer srv.Close()

	mgr := NewManager(filepath.Join(t.TempDir(), "models_cache.json"))
	mgr.hfBaseURL = srv.URL

	cat, err := mgr.GetCatalog(context.Background(), false)
	if err != nil {
		t.Fatal(err)
	}
	if hits.Load() != 1 {
		t.Fatalf("expected 1 HF fetch, got %d", hits.Load())
	}

	var found8B, found70B *ModelOption
	for i := range cat.Models {
		m := &cat.Models[i]
		if m.Repo == "bartowski/Llama-3.1-8B-Instruct-GGUF" {
			found8B = m
		}
		if m.Repo == "bartowski/Llama-3.3-70B-Instruct-GGUF" {
			found70B = m
		}
	}
	if found8B == nil || !found8B.FitsT4 || found8B.Flag != "cocok T4" {
		t.Fatalf("expected 8B Q4_K_M to be cocok T4, got %+v", found8B)
	}
	if found70B == nil || found70B.FitsT4 || found70B.Flag != "tidak muat" {
		t.Fatalf("expected 70B Q4_K_M to be tidak muat, got %+v", found70B)
	}

	// Second call without forceRefresh should use cache (hits remains 1).
	_, err = mgr.GetCatalog(context.Background(), false)
	if err != nil {
		t.Fatal(err)
	}
	if hits.Load() != 1 {
		t.Fatalf("expected cached read (hits=1), got %d", hits.Load())
	}

	// Force refresh should hit HF again.
	_, err = mgr.GetCatalog(context.Background(), true)
	if err != nil {
		t.Fatal(err)
	}
	if hits.Load() != 2 {
		t.Fatalf("expected refresh fetch (hits=2), got %d", hits.Load())
	}
}

func TestBuiltinDeepSeekModelsInCatalogAndFindByID(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`[]`))
	}))
	defer srv.Close()

	mgr := NewManager(filepath.Join(t.TempDir(), "models_cache.json"))
	mgr.hfBaseURL = srv.URL

	cat, err := mgr.GetCatalog(context.Background(), false)
	if err != nil {
		t.Fatal(err)
	}

	wantIDs := []string{
		"deepseek-r1-distill-qwen-7b-heretic",
		"deepseek-r1-distill-qwen-14b-heretic",
		"deepseek-r1-distill-qwen-14b-abliterated",
		"qwen2.5-14b-instruct-abliterated",
		"qwen2.5-14b-instruct",
		"qwen2.5-coder-14b-instruct-abliterated",
		"qwen2.5-coder-14b-instruct",
		"qwen3-14b-abliterated",
		"qwen3-14b",
		"phi-4-14b",
		"deepseek-r1-distill-llama-8b-heretic",
		"deepseek-r1-distill-llama-8b",
		"qwen2.5-7b-instruct-abliterated",
		"qwen2.5-7b-instruct",
		"mistral-7b-instruct-v0.3",
		"gemma-2-9b-it",
		"llama-3.1-8b-instruct",
		"deepseek-r1-distill-qwen-1.5b",
	}
	for _, id := range wantIDs {
		opt, ok := mgr.FindByID(context.Background(), id)
		if !ok {
			t.Fatalf("FindByID(%q) = false, want true", id)
		}
		if !opt.FitsT4 || opt.Flag != "cocok T4" {
			t.Fatalf("%s should be cocok T4, got fits=%v flag=%q est_vram=%.1f", id, opt.FitsT4, opt.Flag, opt.EstVRAMGB)
		}
		if opt.Vision || opt.MMProjFile != "" || opt.MMProjURL != "" {
			t.Fatalf("%s should be text-only (no vision/mmproj), got vision=%v mmproj=%q", id, opt.Vision, opt.MMProjFile)
		}
		if opt.Quant != "Q4_K_M" {
			t.Fatalf("%s quant = %q, want Q4_K_M", id, opt.Quant)
		}

		foundInCat := false
		for _, m := range cat.Models {
			if m.ID == id {
				foundInCat = true
				break
			}
		}
		if !foundInCat {
			t.Fatalf("%s missing from GetCatalog output", id)
		}
	}
}

func TestBuiltin8BVariants_HuihuiVisionAndNoDuplicates(t *testing.T) {
	all := BuiltinModels()
	if len(all) < 150 {
		t.Fatalf("expected >=150 built-in models with 8B variants, got %d", len(all))
	}

	seenID := make(map[string]bool, len(all))
	seenRQ := make(map[string]bool, len(all))
	var foundHuihuiVL bool
	for _, m := range all {
		if seenID[m.ID] {
			t.Fatalf("duplicate model ID in BuiltinModels: %s", m.ID)
		}
		seenID[m.ID] = true

		rq := m.Repo + ":" + m.Quant
		if seenRQ[rq] {
			t.Fatalf("duplicate repo+quant in BuiltinModels: %s", rq)
		}
		seenRQ[rq] = true

		if !m.FitsT4 || m.Flag != "cocok T4" {
			t.Fatalf("built-in model %s should fit T4, got fits=%v flag=%q est=%.1f", m.ID, m.FitsT4, m.Flag, m.EstVRAMGB)
		}
		if m.ID == "huihui-qwen3-vl-8b-instruct-abliterated" {
			foundHuihuiVL = true
			if !m.Vision || m.MMProjFile == "" || m.MMProjURL == "" {
				t.Fatalf("huihui-qwen3-vl-8b-instruct-abliterated must be vision with mmproj, got %+v", m)
			}
		}
	}
	if !foundHuihuiVL {
		t.Fatalf("huihui-qwen3-vl-8b-instruct-abliterated missing from BuiltinModels")
	}
}


