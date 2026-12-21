package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
)

func TestCompletionsRouteForwardsToCompletionPath(t *testing.T) {
	var gotPath, gotReqID, gotDomain string
	var gotBody map[string]any
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		gotReqID = r.Header.Get("X-Request-ID")
		gotDomain = r.Header.Get("X-Cache-Domain")
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &gotBody)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer upstream.Close()

	gin.SetMode(gin.TestMode)
	cfg := Config{UpstreamURL: upstream.URL, Port: "8080", DefaultMaxTokens: 256, DefaultTemp: 0.8}
	r := newRouter(cfg)
	req := httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(`{"prompt":"hi","stream":false}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Request-ID", "req-123")
	req.Header.Set("X-Cache-Domain", "tenant-a")
	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
	}
	if gotPath != "/v1/completions" {
		t.Fatalf("upstream path=%q, want /v1/completions", gotPath)
	}
	if gotReqID != "req-123" || rec.Header().Get("X-Request-ID") != "req-123" {
		t.Fatalf("request id not propagated: upstream=%q downstream=%q", gotReqID, rec.Header().Get("X-Request-ID"))
	}
	if gotDomain != "tenant-a" {
		t.Fatalf("domain=%q, want tenant-a", gotDomain)
	}
	if gotBody["max_tokens"] != float64(256) || gotBody["temperature"] != 0.8 {
		t.Fatalf("defaults not injected: %v", gotBody)
	}
}

func TestChatCompletionsStreamAndGeneratedRequestID(t *testing.T) {
	var gotPath, gotReqID string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		gotReqID = r.Header.Get("X-Request-ID")
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n"))
	}))
	defer upstream.Close()

	gin.SetMode(gin.TestMode)
	cfg := Config{UpstreamURL: upstream.URL, Port: "8080", DefaultMaxTokens: 256, DefaultTemp: 0.8}
	r := newRouter(cfg)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"messages":[],"stream":true}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status=%d", rec.Code)
	}
	if gotPath != "/v1/chat/completions" {
		t.Fatalf("upstream path=%q", gotPath)
	}
	if gotReqID == "" || rec.Header().Get("X-Request-ID") != gotReqID {
		t.Fatalf("generated request id not propagated: upstream=%q downstream=%q", gotReqID, rec.Header().Get("X-Request-ID"))
	}
	if !strings.Contains(rec.Body.String(), "data: [DONE]") {
		t.Fatalf("SSE stream not passed through: %q", rec.Body.String())
	}
}

func TestWebUIRoutesProxyToEngine(t *testing.T) {
	var paths []string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		paths = append(paths, r.Method+" "+r.URL.Path)
		_, _ = w.Write([]byte("ok:" + r.URL.Path))
	}))
	defer upstream.Close()

	gin.SetMode(gin.TestMode)
	cfg := Config{UpstreamURL: upstream.URL, Port: "8080", DefaultMaxTokens: 256, DefaultTemp: 0.8}
	gateway := httptest.NewServer(newRouter(cfg))
	defer gateway.Close()
	for _, tc := range []struct{ method, path string }{
		{http.MethodGet, "/"},
		{http.MethodGet, "/static/app.js"},
		{http.MethodGet, "/metrics"},
		{http.MethodPost, "/api/bench"},
		{http.MethodPost, "/api/cache/clear"},
	} {
		var body io.Reader
		if tc.method == http.MethodPost {
			body = strings.NewReader(`{}`)
		}
		req, err := http.NewRequest(tc.method, gateway.URL+tc.path, body)
		if err != nil {
			t.Fatal(err)
		}
		if tc.method == http.MethodPost {
			req.Header.Set("Content-Type", "application/json")
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("%s %s: %v", tc.method, tc.path, err)
		}
		raw, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("%s %s status=%d", tc.method, tc.path, resp.StatusCode)
		}
		if !strings.Contains(string(raw), "ok:"+tc.path) {
			t.Fatalf("%s %s body=%q", tc.method, tc.path, string(raw))
		}
	}
	if len(paths) != 5 {
		t.Fatalf("upstream paths=%v", paths)
	}
}
