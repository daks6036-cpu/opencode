package config

import (
	"fmt"
	"strings"

	"github.com/opencode-ai/opencode/internal/llm/models"
	"github.com/spf13/viper"
)

// UpdateProviderAPIKey sets or clears a provider's API key. The change is
// applied to the in-memory config, to viper's precedence layer, and persisted
// to the user config file so it survives restarts.
func UpdateProviderAPIKey(provider models.ModelProvider, apiKey string) error {
	if cfg == nil {
		return fmt.Errorf("config not loaded")
	}
	if cfg.Providers == nil {
		cfg.Providers = make(map[models.ModelProvider]Provider)
	}

	disabled := strings.TrimSpace(apiKey) == ""
	cfg.Providers[provider] = Provider{
		APIKey:   apiKey,
		Disabled: disabled,
	}

	viper.Set(fmt.Sprintf("providers.%s.apiKey", provider), apiKey)
	viper.Set(fmt.Sprintf("providers.%s.disabled", provider), disabled)

	return updateCfgFile(func(c *Config) {
		if c.Providers == nil {
			c.Providers = make(map[models.ModelProvider]Provider)
		}
		c.Providers[provider] = Provider{
			APIKey:   apiKey,
			Disabled: disabled,
		}
	})
}
