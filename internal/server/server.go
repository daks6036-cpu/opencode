// Package server exposes the full OpenCode application over an HTTP API so
// external front-ends can drive real sessions, messages, and providers.
package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/opencode-ai/opencode/internal/app"
	"github.com/opencode-ai/opencode/internal/config"
	"github.com/opencode-ai/opencode/internal/llm/agent"
	"github.com/opencode-ai/opencode/internal/llm/models"
	"github.com/opencode-ai/opencode/internal/message"
)

// Server serves the OpenCode HTTP API.
type Server struct {
	app  *app.App
	host string
	port int

	// mu serializes agent refreshes with request starts.
	mu sync.Mutex

	// keysDirty marks that provider keys changed and the agent's provider
	// still needs to be rebuilt with the new credentials.
	keysDirty atomic.Bool
	// pendingModel holds a model switch requested while the agent was busy.
	pendingModel atomic.Value // string

	// lastErrors records the last agent error per session so clients can
	// surface failures after a run finishes.
	lastErrors sync.Map // sessionID -> string
}

// New creates an API server for the given app.
func New(a *app.App, host string, port int) *Server {
	s := &Server{app: a, host: host, port: port}
	s.pendingModel.Store("")
	return s
}

// ---------- DTOs ----------

type providerInfo struct {
	ID       string `json:"id"`
	Name     string `json:"name"`
	HasKey   bool   `json:"hasKey"`
	Disabled bool   `json:"disabled"`
}

type modelInfo struct {
	ID       string `json:"id"`
	Name     string `json:"name"`
	Provider string `json:"provider"`
}

type sessionInfo struct {
	ID           string  `json:"id"`
	Title        string  `json:"title"`
	CreatedAt    int64   `json:"createdAt"`
	UpdatedAt    int64   `json:"updatedAt"`
	MessageCount int64   `json:"messageCount"`
	Cost         float64 `json:"cost"`
}

type toolCallView struct {
	ID       string `json:"id"`
	Name     string `json:"name"`
	Input    string `json:"input"`
	Finished bool   `json:"finished"`
}

type toolResultView struct {
	ToolCallID string `json:"toolCallId"`
	Content    string `json:"content"`
	IsError    bool   `json:"isError"`
}

type messageView struct {
	ID        string         `json:"id"`
	Role      string         `json:"role"`
	Content   string         `json:"content"`
	Reasoning string         `json:"reasoning,omitempty"`
	Model     string         `json:"model,omitempty"`
	CreatedAt int64          `json:"createdAt"`
	UpdatedAt int64          `json:"updatedAt"`
	Done      bool           `json:"done"`
	ToolCalls []toolCallView `json:"toolCalls,omitempty"`
	Results   []toolResultView `json:"results,omitempty"`
}

// ---------- helpers ----------

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeErr(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}

func readJSON(r *http.Request, v any) error {
	defer r.Body.Close()
	dec := json.NewDecoder(http.MaxBytesReader(nil, r.Body, 1<<20))
	return dec.Decode(v)
}

var knownProviders = []struct {
	ID   models.ModelProvider
	Name string
}{
	{models.ProviderAnthropic, "Anthropic"},
	{models.ProviderOpenAI, "OpenAI"},
	{models.ProviderGemini, "Google Gemini"},
	{models.ProviderGROQ, "Groq"},
	{models.ProviderOpenRouter, "OpenRouter"},
	{models.ProviderXAI, "xAI"},
	{models.ProviderAzure, "Azure OpenAI"},
	{models.ProviderBedrock, "AWS Bedrock"},
	{models.ProviderVertexAI, "Google Vertex AI"},
	{models.ProviderCopilot, "GitHub Copilot"},
	{models.ProviderLocal, "Local server"},
}

var preferredDefaultModel = map[models.ModelProvider]models.ModelID{
	models.ProviderAnthropic:   models.Claude4Sonnet,
	models.ProviderOpenAI:     models.GPT41,
	models.ProviderGemini:     models.Gemini25,
	models.ProviderGROQ:       models.QWENQwq,
	models.ProviderOpenRouter: models.OpenRouterClaude37Sonnet,
	models.ProviderXAI:        models.XAIGrok3Beta,
	models.ProviderAzure:      models.AzureGPT41,
	models.ProviderBedrock:    models.BedrockClaude37Sonnet,
	models.ProviderVertexAI:   models.VertexAIGemini25,
	models.ProviderCopilot:    models.CopilotGPT4o,
}

func isKnownProvider(p models.ModelProvider) bool {
	for _, kp := range knownProviders {
		if kp.ID == p {
			return true
		}
	}
	return false
}

func defaultModelFor(p models.ModelProvider) models.ModelID {
	if pref, ok := preferredDefaultModel[p]; ok {
		if m, ok := models.SupportedModels[pref]; ok && m.Provider == p {
			return pref
		}
	}
	ids := make([]models.ModelID, 0)
	for id, m := range models.SupportedModels {
		if m.Provider == p {
			ids = append(ids, id)
		}
	}
	if len(ids) == 0 {
		return ""
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
	return ids[0]
}

func firstKeyedModel() models.ModelID {
	type pv struct {
		p models.ModelProvider
		rank int
	}
	list := make([]pv, 0, len(models.ProviderPopularity))
	for p, rank := range models.ProviderPopularity {
		list = append(list, pv{p, rank})
	}
	sort.Slice(list, func(i, j int) bool { return list[i].rank < list[j].rank })
	for _, e := range list {
		cfg := config.Get()
		if cfg != nil && cfg.Providers[e.p].APIKey != "" {
			if dm := defaultModelFor(e.p); dm != "" {
				return dm
			}
		}
	}
	return ""
}

func currentCoderModel() models.ModelID {
	cfg := config.Get()
	if cfg == nil {
		return ""
	}
	return cfg.Agents[config.AgentCoder].Model
}

// refreshAgentLocked rebuilds the coder agent (coder, title, and
// summarizer providers) so it picks up new provider keys and a pending
// model switch. Caller must hold s.mu.
func (s *Server) refreshAgentLocked() {
	if !s.keysDirty.Load() {
		return
	}
	target := currentCoderModel()
	if pm, ok := s.pendingModel.Load().(string); ok && pm != "" {
		target = models.ModelID(pm)
	}
	if target == "" {
		return
	}
	if target != currentCoderModel() {
		if err := config.UpdateAgentModel(config.AgentCoder, target); err != nil {
			return // stays dirty; retried on the next request
		}
	}
	if err := s.app.RefreshCoderAgent(); err != nil {
		return // stays dirty; retried on the next request
	}
	s.keysDirty.Store(false)
	s.pendingModel.Store("")
}

// ---------- request handlers ----------

func (s *Server) handleState(w http.ResponseWriter, r *http.Request) {
	s.mu.Lock()
	active := s.app.CoderAgent.Model()
	busy := s.app.CoderAgent.IsBusy()
	s.mu.Unlock()

	cfg := config.Get()
	providers := make([]providerInfo, 0, len(knownProviders))
	for _, kp := range knownProviders {
		pc := cfg.Providers[kp.ID]
		providers = append(providers, providerInfo{
			ID:       string(kp.ID),
			Name:     kp.Name,
			HasKey:   pc.APIKey != "",
			Disabled: pc.Disabled,
		})
	}

	modelList := make([]modelInfo, 0, len(models.SupportedModels))
	for id, m := range models.SupportedModels {
		if m.Provider == models.ProviderMock {
			continue
		}
		modelList = append(modelList, modelInfo{
			ID:       string(id),
			Name:     m.Name,
			Provider: string(m.Provider),
		})
	}
	sort.Slice(modelList, func(i, j int) bool {
		ri, okI := models.ProviderPopularity[models.ModelProvider(modelList[i].Provider)]
		rj, okJ := models.ProviderPopularity[models.ModelProvider(modelList[j].Provider)]
		if !okI {
			ri = 999
		}
		if !okJ {
			rj = 999
		}
		if ri != rj {
			return ri < rj
		}
		if modelList[i].Provider != modelList[j].Provider {
			return modelList[i].Provider < modelList[j].Provider
		}
		return modelList[i].Name < modelList[j].Name
	})

	active := s.app.CoderAgent.Model()
	writeJSON(w, http.StatusOK, map[string]any{
		"busy":       busy,
		"model":      modelInfo{ID: string(active.ID), Name: active.Name, Provider: string(active.Provider)},
		"coderModel": string(currentCoderModel()),
		"providers":  providers,
		"models":     modelList,
		"workingDir": config.WorkingDirectory(),
	})
}

func (s *Server) handleListSessions(w http.ResponseWriter, r *http.Request) {
	sessions, err := s.app.Sessions.List(r.Context())
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	out := make([]sessionInfo, 0, len(sessions))
	for _, sess := range sessions {
		// Hide helper sessions (title generation, task sub-sessions).
		if sess.ParentSessionID != "" || strings.HasPrefix(sess.ID, "title-") {
			continue
		}
		out = append(out, sessionInfo{
			ID:           sess.ID,
			Title:        sess.Title,
			CreatedAt:    sess.CreatedAt,
			UpdatedAt:    sess.UpdatedAt,
			MessageCount: sess.MessageCount,
			Cost:         sess.Cost,
		})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].UpdatedAt > out[j].UpdatedAt })
	writeJSON(w, http.StatusOK, map[string]any{"sessions": out})
}

func (s *Server) handleCreateSession(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Title string `json:"title"`
	}
	if r.ContentLength > 0 {
		if err := readJSON(r, &req); err != nil && !errors.Is(err, http.ErrBodyReadAfterClose) {
			// empty body is fine
		}
	}
	title := strings.TrimSpace(req.Title)
	if title == "" {
		title = "New chat"
	}
	sess, err := s.app.Sessions.Create(r.Context(), title)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusCreated, map[string]any{"session": sessionInfo{
		ID:        sess.ID,
		Title:     sess.Title,
		CreatedAt: sess.CreatedAt,
		UpdatedAt: sess.UpdatedAt,
	}})
}

func (s *Server) handleDeleteSession(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	sess, err := s.app.Sessions.Get(r.Context(), id)
	if err != nil {
		writeErr(w, http.StatusNotFound, "session not found")
		return
	}
	s.mu.Lock()
	s.app.CoderAgent.Cancel(sess.ID)
	s.mu.Unlock()
	if err := s.app.Messages.DeleteSessionMessages(r.Context(), sess.ID); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	if err := s.app.Sessions.Delete(r.Context(), sess.ID); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	s.lastErrors.Delete(sess.ID)
	writeJSON(w, http.StatusOK, map[string]any{"ok": true})
}

func viewMessage(m message.Message) messageView {
	v := messageView{
		ID:        m.ID,
		Role:      string(m.Role),
		Model:     string(m.Model),
		CreatedAt: m.CreatedAt,
		UpdatedAt: m.UpdatedAt,
		Done:      m.FinishPart() != nil,
	}
	for _, part := range m.Parts {
		switch p := part.(type) {
		case message.TextContent:
			v.Content += p.Text
		case message.ReasoningContent:
			v.Reasoning += p.Thinking
		case message.ToolCall:
			v.ToolCalls = append(v.ToolCalls, toolCallView{
				ID:       p.ID,
				Name:     p.Name,
				Input:    p.Input,
				Finished: p.Finished,
			})
		case message.ToolResult:
			v.Results = append(v.Results, toolResultView{
				ToolCallID: p.ToolCallID,
				Content:    p.Content,
				IsError:    p.IsError,
			})
		}
	}
	return v
}

func (s *Server) handleListMessages(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if _, err := s.app.Sessions.Get(r.Context(), id); err != nil {
		writeErr(w, http.StatusNotFound, "session not found")
		return
	}
	msgs, err := s.app.Messages.List(r.Context(), id)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	views := make([]messageView, 0, len(msgs))
	for _, m := range msgs {
		views = append(views, viewMessage(m))
	}
	s.mu.Lock()
	sessionBusy := s.app.CoderAgent.IsSessionBusy(id)
	s.mu.Unlock()
	resp := map[string]any{
		"messages": views,
		"busy":     sessionBusy,
	}
	if ev, ok := s.lastErrors.Load(id); ok {
		if !sessionBusy {
			resp["error"] = ev.(string)
		}
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) handleSendMessage(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	var req struct {
		Content string `json:"content"`
	}
	if err := readJSON(r, &req); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid JSON body")
		return
	}
	content := strings.TrimSpace(req.Content)
	if content == "" {
		writeErr(w, http.StatusBadRequest, "message content is required")
		return
	}
	sess, err := s.app.Sessions.Get(r.Context(), id)
	if err != nil {
		writeErr(w, http.StatusNotFound, "session not found")
		return
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if s.app.CoderAgent.IsSessionBusy(sess.ID) {
		writeErr(w, http.StatusConflict, "session is busy")
		return
	}

	// Rebuild the agent if provider keys changed since it was created.
	s.refreshAgentLocked()

	// Fail fast with a clear message when the active provider has no key.
	if m, ok := models.SupportedModels[s.app.CoderAgent.Model().ID]; ok {
		cfg := config.Get()
		if cfg != nil && cfg.Providers[m.Provider].APIKey == "" {
			writeErr(w, http.StatusBadRequest,
				fmt.Sprintf("No API key configured for provider %q — open Settings and add one.", m.Provider))
			return
		}
	}

	s.lastErrors.Delete(sess.ID)
	s.app.Permissions.AutoApproveSession(sess.ID)

	events, err := s.app.CoderAgent.Run(context.Background(), sess.ID, content)
	if err != nil {
		if errors.Is(err, agent.ErrSessionBusy) {
			writeErr(w, http.StatusConflict, "session is busy")
			return
		}
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}

	// Drain the run channel so the agent goroutine never blocks, and keep
	// the last error visible to polling clients.
	go func(sessionID string, events <-chan agent.AgentEvent) {
		for ev := range events {
			switch ev.Type {
			case agent.AgentEventTypeError:
				if ev.Error != nil &&
					!errors.Is(ev.Error, agent.ErrRequestCancelled) &&
					!errors.Is(ev.Error, context.Canceled) {
					s.lastErrors.Store(sessionID, ev.Error.Error())
				}
			case agent.AgentEventTypeResponse:
				s.lastErrors.Delete(sessionID)
			}
		}
	}(sess.ID, events)

	writeJSON(w, http.StatusAccepted, map[string]any{"ok": true})
}

func (s *Server) handleCancel(w http.ResponseWriter, r *http.Request) {
	var req struct {
		SessionID string `json:"sessionId"`
	}
	if err := readJSON(r, &req); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid JSON body")
		return
	}
	s.mu.Lock()
	s.app.CoderAgent.Cancel(req.SessionID)
	s.mu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{"ok": true})
}

func (s *Server) handleSetKey(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Provider string `json:"provider"`
		APIKey   string `json:"apiKey"`
	}
	if err := readJSON(r, &req); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid JSON body")
		return
	}
	p := models.ModelProvider(req.Provider)
	if !isKnownProvider(p) {
		writeErr(w, http.StatusBadRequest, "unknown provider")
		return
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if err := config.UpdateProviderAPIKey(p, req.APIKey); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	s.keysDirty.Store(true)

	switchedTo := ""
	if strings.TrimSpace(req.APIKey) != "" {
		cur := currentCoderModel()
		m, ok := models.SupportedModels[cur]
		if !ok || m.Provider != p {
			if dm := defaultModelFor(p); dm != "" {
				s.pendingModel.Store(string(dm))
				switchedTo = string(dm)
			}
		}
	} else {
		// Key removed: if the active model's provider lost its key, fall
		// back to another configured provider.
		cur := currentCoderModel()
		m, ok := models.SupportedModels[cur]
		cfg := config.Get()
		if ok && cfg != nil && cfg.Providers[m.Provider].APIKey == "" {
			if dm := firstKeyedModel(); dm != "" {
				s.pendingModel.Store(string(dm))
				switchedTo = string(dm)
			}
		}
	}

	pending := false
	if s.app.CoderAgent.IsBusy() {
		pending = true
	} else {
		s.refreshAgentLocked()
		pending = s.keysDirty.Load()
	}

	// Re-read provider states after the update.
	cfg := config.Get()
	providers := make([]providerInfo, 0, len(knownProviders))
	for _, kp := range knownProviders {
		pc := cfg.Providers[kp.ID]
		providers = append(providers, providerInfo{
			ID:       string(kp.ID),
			Name:     kp.Name,
			HasKey:   pc.APIKey != "",
			Disabled: pc.Disabled,
		})
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"ok":         true,
		"switchedTo": switchedTo,
		"pending":    pending,
		"providers":  providers,
	})
}

func (s *Server) handleSetModel(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Model string `json:"model"`
	}
	if err := readJSON(r, &req); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid JSON body")
		return
	}
	id := models.ModelID(req.Model)
	m, ok := models.SupportedModels[id]
	if !ok || m.Provider == models.ProviderMock {
		writeErr(w, http.StatusBadRequest, "unknown model")
		return
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if s.app.CoderAgent.IsBusy() {
		writeErr(w, http.StatusConflict, "cannot change model while a message is being generated")
		return
	}
	newModel, err := s.app.CoderAgent.Update(config.AgentCoder, id)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	s.keysDirty.Store(false)
	s.pendingModel.Store("")
	writeJSON(w, http.StatusOK, map[string]any{
		"ok": true,
		"model": modelInfo{
			ID:       string(newModel.ID),
			Name:     newModel.Name,
			Provider: string(newModel.Provider),
		},
	})
}

// ---------- plumbing ----------

// Handler builds the HTTP mux for the API.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/state", s.handleState)
	mux.HandleFunc("GET /api/sessions", s.handleListSessions)
	mux.HandleFunc("POST /api/sessions", s.handleCreateSession)
	mux.HandleFunc("DELETE /api/sessions/{id}", s.handleDeleteSession)
	mux.HandleFunc("GET /api/sessions/{id}/messages", s.handleListMessages)
	mux.HandleFunc("POST /api/sessions/{id}/messages", s.handleSendMessage)
	mux.HandleFunc("POST /api/cancel", s.handleCancel)
	mux.HandleFunc("POST /api/keys", s.handleSetKey)
	mux.HandleFunc("POST /api/model", s.handleSetModel)
	mux.HandleFunc("GET /api/health", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true})
	})
	return mux
}

// Run serves the API until ctx is cancelled.
func (s *Server) Run(ctx context.Context) error {
	srv := &http.Server{
		Addr:              fmt.Sprintf("%s:%d", s.host, s.port),
		Handler:           s.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
	}
	go func() {
		<-ctx.Done()
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutdownCtx)
	}()
	err := srv.ListenAndServe()
	if errors.Is(err, http.ErrServerClosed) {
		return nil
	}
	return err
}
