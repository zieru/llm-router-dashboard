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
