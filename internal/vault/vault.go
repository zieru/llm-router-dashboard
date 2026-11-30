package vault

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
)

// Account represents a Google account entry discovered in the vault directory.
type Account struct {
	Index        int    `json:"index"`
	Name         string `json:"name"`
	TokenPath    string `json:"token_path"`
	TokenPresent bool   `json:"token_present"`
	Mode         string `json:"mode,omitempty"`
}

// Discover scans vaultDir for subdirectories (`vault/<name>/token.json`).
// It returns all discovered account entries sorted by name.
// If accountCount > 0, active accounts are capped to at most accountCount.
func Discover(vaultDir string, accountCount int) (all []Account, active []Account, err error) {
	entries, err := os.ReadDir(vaultDir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil, nil
		}
		return nil, nil, fmt.Errorf("read vault dir %q: %w", vaultDir, err)
	}

	sort.Slice(entries, func(i, j int) bool {
		return entries[i].Name() < entries[j].Name()
	})

	idx := 0
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		name := entry.Name()
		tokenPath := filepath.Join(vaultDir, name, "token.json")
		info, statErr := os.Stat(tokenPath)
		acc := Account{
			Index:     idx,
			Name:      name,
			TokenPath: tokenPath,
		}
		if statErr == nil && !info.IsDir() {
			acc.TokenPresent = true
			perm := info.Mode().Perm()
			acc.Mode = fmt.Sprintf("%04o", perm)
			if perm != 0o600 {
				// Enforce 0600 on OAuth token files when possible.
				if chmodErr := os.Chmod(tokenPath, 0o600); chmodErr == nil {
					acc.Mode = "0600"
				}
			}
		}
		all = append(all, acc)
		idx++
	}

	for _, acc := range all {
		if !acc.TokenPresent {
			continue
		}
		if accountCount > 0 && len(active) >= accountCount {
			break
		}
		active = append(active, acc)
	}

	return all, active, nil
}
