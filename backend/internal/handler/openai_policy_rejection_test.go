//go:build unit

package handler

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/Wei-Shaw/sub2api/internal/pkg/openai_compat"
	"github.com/Wei-Shaw/sub2api/internal/server/middleware"
	"github.com/Wei-Shaw/sub2api/internal/service"
	coderws "github.com/coder/websocket"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func TestOpenAIPolicyRejectionMessagesStopsAfterFirstAccount(t *testing.T) {
	rec, upstream := serveMessagesScenario(t, preContentFailoverScenario{
		accounts: preContentAccounts(2),
		respond: func(call int) (*http.Response, error) {
			if call > 1 {
				return preContentSSEResponse(io.NopCloser(strings.NewReader(preContentHandlerSuccess))), nil
			}
			return &http.Response{
				StatusCode: http.StatusBadGateway,
				Header:     http.Header{"Content-Type": []string{"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"error":{"code":"invalid_prompt","message":"Please try again..."}}`)),
			}, nil
		},
	})
	require.Equal(t, 1, upstream.calls(), "body: %q", rec.Body.String())
	require.Equal(t, http.StatusBadGateway, rec.Code)
	require.Equal(t, "invalid_prompt", gjson.Get(rec.Body.String(), "error.code").String())
	require.Equal(t, "Upstream service temporarily unavailable", gjson.Get(rec.Body.String(), "error.message").String())
}

func TestOpenAIPolicyRejectionFailoverEnvelopeKeepsOriginalMapping(t *testing.T) {
	gin.SetMode(gin.TestMode)
	h := &OpenAIGatewayHandler{}
	for _, status := range []int{http.StatusBadRequest, http.StatusBadGateway, http.StatusTooManyRequests, http.StatusForbidden} {
		rec := httptest.NewRecorder()
		c, _ := gin.CreateTestContext(rec)
		err := &service.UpstreamFailoverError{
			StatusCode:   status,
			ResponseBody: []byte(`{"error":{"code":"bio_policy","message":"Blocked"}}`),
		}
		service.StopOpenAIPolicyFailover(c, &service.Account{Platform: service.PlatformOpenAI}, err)
		wantStatus, wantType, wantMessage := h.mapUpstreamError(status)
		h.handleFailoverExhausted(c, err, false)
		require.Equal(t, wantStatus, rec.Code)
		require.Equal(t, wantType, gjson.Get(rec.Body.String(), "error.type").String())
		require.Equal(t, wantMessage, gjson.Get(rec.Body.String(), "error.message").String())
		require.Equal(t, "bio_policy", gjson.Get(rec.Body.String(), "error.code").String())
	}
}

func TestOpenAIPolicyRejectionMessagesStreamStopsAfterFirstAccount(t *testing.T) {
	rec, upstream := serveMessagesScenario(t, preContentFailoverScenario{
		accounts: preContentAccounts(2),
		respond: func(call int) (*http.Response, error) {
			if call > 1 {
				return preContentSSEResponse(io.NopCloser(strings.NewReader(preContentHandlerSuccess))), nil
			}
			return preContentSSEResponse(io.NopCloser(strings.NewReader(
				`data: {"type":"error","code":"invalid_prompt","message":"Please try again..."}` + "\n\n",
			))), nil
		},
	})
	require.Equal(t, 1, upstream.calls(), "body: %q", rec.Body.String())
	require.Contains(t, rec.Body.String(), "invalid_prompt")
}

func TestOpenAIPolicyRejectionWSExhaustionKeepsCloseStatusAndAddsCode(t *testing.T) {
	gin.SetMode(gin.TestMode)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := coderws.Accept(w, r, nil)
		if err != nil {
			t.Error(err)
			return
		}
		defer func() { _ = conn.CloseNow() }()
		c, _ := gin.CreateTestContext(httptest.NewRecorder())
		c.Request = r
		failure := &service.UpstreamFailoverError{StatusCode: http.StatusBadGateway, ResponseBody: []byte(`{"error":{"code":"bio_policy"}}`)}
		service.StopOpenAIPolicyFailover(c, &service.Account{Platform: service.PlatformOpenAI}, failure)
		closeOpenAIWSFailoverExhausted(c, conn, failure)
	}))
	defer server.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	client, _, err := coderws.Dial(ctx, "ws"+strings.TrimPrefix(server.URL, "http"), nil)
	require.NoError(t, err)
	defer func() { _ = client.CloseNow() }()
	_, payload, err := client.Read(ctx)
	require.NoError(t, err)
	require.Equal(t, "bio_policy", gjson.GetBytes(payload, "error.code").String())
	require.Equal(t, "upstream service temporarily unavailable", gjson.GetBytes(payload, "error.message").String())
	_, _, err = client.Read(ctx)
	require.Equal(t, coderws.StatusTryAgainLater, coderws.CloseStatus(err))
}

func TestOpenAIPolicyRejectionChatFallbackLeavesSchedulerNeutral(t *testing.T) {
	service.EnableOpenAIAdvancedSchedulerStickyWeightedForTest(t)
	for _, stream := range []bool{false, true} {
		for _, code := range []string{"invalid_prompt", "server_error", "content_filter", "stop"} {
			t.Run(fmt.Sprintf("stream=%t/%s", stream, code), func(t *testing.T) {
				accounts := preContentAccounts(2)
				for i := range accounts {
					accounts[i].Extra = map[string]any{
						openai_compat.ExtraKeyResponsesMode: string(openai_compat.ResponsesSupportModeForceChatCompletions),
					}
				}
				payload := fmt.Sprintf(`{"error":{"code":%q,"message":"Please try again"},"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}`, code)
				if code == "content_filter" || code == "stop" {
					deltaField := "message"
					if stream {
						deltaField = "delta"
					}
					payload = fmt.Sprintf(`{"id":"chatcmpl_filter","choices":[{"index":0,%q:{"content":""},"finish_reason":%q}],"usage":{"prompt_tokens":3,"completion_tokens":0,"total_tokens":3}}`, deltaField, code)
				}
				var metrics service.OpenAIAccountSchedulerMetricsSnapshot
				rec, upstream := serveMessagesScenario(t, preContentFailoverScenario{
					accounts:    accounts,
					requestBody: fmt.Sprintf(`{"model":"gpt-5.4","max_tokens":32,"messages":[{"role":"user","content":"hello"}],"stream":%t}`, stream),
					respond: func(_ int) (*http.Response, error) {
						if stream {
							return preContentSSEResponse(io.NopCloser(strings.NewReader("data: " + payload + "\n\ndata: [DONE]\n\n"))), nil
						}
						return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"application/json"}}, Body: io.NopCloser(strings.NewReader(payload))}, nil
					},
					afterRequest: func(gateway *service.OpenAIGatewayService) {
						metrics = gateway.SnapshotOpenAIAccountSchedulerMetrics()
					},
				})
				require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
				require.Equal(t, 1, upstream.calls())
				require.Zero(t, metrics.AccountSwitchTotal)
				if code == "invalid_prompt" || code == "content_filter" {
					require.Contains(t, rec.Body.String(), fmt.Sprintf(`"error":{"code":%q}`, code))
					require.Zero(t, metrics.RuntimeStatsAccountCount, "policy response must not be reported as a successful or failed account result")
				} else {
					require.NotContains(t, rec.Body.String(), `"error":`)
					require.Equal(t, 1, metrics.RuntimeStatsAccountCount, "ordinary response retains its original scheduler reporting")
				}
			})
		}
	}
}

func TestOpenAIPolicyRejectionAlphaSearchPATPreservesFailure(t *testing.T) {
	gin.SetMode(gin.TestMode)
	service.EnableOpenAIAdvancedSchedulerStickyWeightedForTest(t)
	for _, tt := range []struct {
		name, event, wantCode string
	}{
		{"failed policy", `data: {"type":"response.failed","response":{"status":"failed","error":{"code":"invalid_prompt","message":"Please try again..."}}}`, "invalid_prompt"},
		{"named policy", "event: error\n" + `data: {"error":{"code":"invalid_prompt","message":"Please try again..."}}`, "invalid_prompt"},
		{"filtered", `data: {"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"content_filter"}}}`, "content_filter"},
		{"ordinary failure", `data: {"type":"response.failed","response":{"status":"failed","error":{"code":"server_error"}}}`, ""},
		{"ordinary incomplete", `data: {"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"}}}`, ""},
		{"ordinary terminal supersedes named error", "event: error\ndata: " + `{"type":"invalid_request_error","code":"invalid_prompt"}` + "\n\n" + `data: {"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"}}}`, ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			account := newPinnedCodexAccount(1, service.StatusActive, true, false)
			account.Concurrency = 0
			account.Type = service.AccountTypeOAuth
			account.Credentials = map[string]any{
				"access_token": "at-test-token", "auth_mode": service.OpenAIAuthModePersonalAccessToken,
				"chatgpt_account_id": "chatgpt-account", "chatgpt_account_is_fedramp": true,
			}
			repo := &openAIWSFailoverHandlerAccountRepoStub{accounts: []service.Account{account}}
			upstream := &preContentFailoverUpstream{respond: func(_ int) (*http.Response, error) {
				return preContentSSEResponse(io.NopCloser(strings.NewReader(tt.event + "\n\n"))), nil
			}}
			cfg := &config.Config{RunMode: config.RunModeSimple}
			billing := service.NewBillingCacheService(nil, nil, nil, nil, nil, nil, cfg, nil)
			t.Cleanup(billing.Stop)
			gateway := service.NewOpenAIGatewayService(repo, nil, nil, nil, nil, nil, nil, cfg,
				nil, nil, service.NewBillingService(cfg, nil), service.NewRateLimitService(repo, nil, cfg, nil, nil), billing, upstream,
				&service.DeferredService{}, nil, nil, nil, nil, nil, nil, nil)
			h := NewOpenAIGatewayHandler(gateway, service.NewConcurrencyService(nil), billing, &service.APIKeyService{}, nil, nil, nil, nil, cfg)
			h.maxAccountSwitches = 3
			rec := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(rec)
			c.Request = httptest.NewRequest(http.MethodPost, "/v1/alpha/search", strings.NewReader(`{"model":"gpt-5.6-sol","commands":{"search_query":[{"q":"news"}]}}`))
			group := &service.Group{ID: 42, Platform: service.PlatformOpenAI}
			c.Set(string(middleware.ContextKeyAPIKey), &service.APIKey{ID: 1, GroupID: &group.ID, Group: group, User: &service.User{ID: 2}})
			c.Set(string(middleware.ContextKeyUser), middleware.AuthSubject{UserID: 2})
			h.AlphaSearch(c)
			metrics := gateway.SnapshotOpenAIAccountSchedulerMetrics()
			require.Equal(t, 1, upstream.calls())
			require.Equal(t, http.StatusBadGateway, rec.Code)
			require.Zero(t, metrics.AccountSwitchTotal)
			if tt.wantCode != "" {
				require.JSONEq(t, fmt.Sprintf(`{"error":{"type":"upstream_error","message":"Upstream request failed","code":%q}}`, tt.wantCode), rec.Body.String())
				require.Zero(t, metrics.RuntimeStatsAccountCount)
			} else {
				require.JSONEq(t, `{"error":{"type":"upstream_error","message":"Upstream request failed"}}`, rec.Body.String())
				require.Equal(t, 1, metrics.RuntimeStatsAccountCount)
			}
		})
	}
}

func TestOpenAIPolicyRejectionOrdinaryIncompleteReportsScheduleResult(t *testing.T) {
	service.EnableOpenAIAdvancedSchedulerStickyWeightedForTest(t)
	for _, reason := range []string{"max_output_tokens", "content_filter"} {
		t.Run(reason, func(t *testing.T) {
			body := "data: " + `{"type":"error","error":{"code":"invalid_prompt","message":"Please try again..."}}` + "\n\n" +
				"data: " + `{"type":"response.incomplete","response":{"id":"resp_x","status":"incomplete","output":[],"incomplete_details":{"reason":"` + reason + `"},"usage":{"input_tokens":3,"output_tokens":2}}}` + "\n\n"
			upstream := &preContentFailoverUpstream{respond: func(_ int) (*http.Response, error) {
				return preContentSSEResponse(io.NopCloser(strings.NewReader(body))), nil
			}}
			h := newOpenAIResponsesFailoverTestHandler(t, upstream)
			c, rec := newAstraProFailoverContext(t, `{"model":"gpt-5.4","input":"hello","stream":false}`)
			h.Responses(c)
			metrics := h.gatewayService.SnapshotOpenAIAccountSchedulerMetrics()
			require.Equal(t, 1, upstream.calls())
			require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
			require.Equal(t, reason, gjson.Get(rec.Body.String(), "incomplete_details.reason").String())
			require.Zero(t, metrics.AccountSwitchTotal)
			if reason == "content_filter" {
				require.Zero(t, metrics.RuntimeStatsAccountCount)
			} else {
				require.Equal(t, 1, metrics.RuntimeStatsAccountCount)
			}
		})
	}
}

func TestOpenAIPolicyRejectionResponsesToMessagesSelectedTerminal(t *testing.T) {
	service.EnableOpenAIAdvancedSchedulerStickyWeightedForTest(t)
	const provisional = "event: error\ndata: " + `{"type":"invalid_request_error","code":"invalid_prompt","message":"Please try again"}` + "\n\n"
	for _, stream := range []bool{false, true} {
		for _, tt := range []struct {
			name, prefix, terminal, reason, wantStop, wantCode string
		}{
			{"policy", "", "incomplete", "content_filter", "end_turn", "content_filter"},
			{"policy supersedes preliminary", provisional, "incomplete", "content_filter", "end_turn", "content_filter"},
			{"ordinary incomplete", "", "incomplete", "max_output_tokens", "max_tokens", ""},
			{"ordinary incomplete supersedes preliminary", provisional, "incomplete", "max_output_tokens", "max_tokens", ""},
			{"ordinary completion supersedes preliminary", provisional, "completed", "", "end_turn", ""},
		} {
			t.Run(fmt.Sprintf("stream=%t/%s", stream, tt.name), func(t *testing.T) {
				details := ""
				if tt.reason != "" {
					details = fmt.Sprintf(`,"incomplete_details":{"reason":%q}`, tt.reason)
				}
				body := tt.prefix + fmt.Sprintf("data: "+`{"type":"response.%s","response":{"id":"resp_x","object":"response","status":%q,"output":[],"usage":{"input_tokens":3,"output_tokens":2}%s}}`+"\n\n", tt.terminal, tt.terminal, details)
				var metrics service.OpenAIAccountSchedulerMetricsSnapshot
				rec, upstream := serveMessagesScenario(t, preContentFailoverScenario{
					accounts:    preContentAccounts(2),
					requestBody: fmt.Sprintf(`{"model":"gpt-5.4","max_tokens":32,"messages":[{"role":"user","content":"hello"}],"stream":%t}`, stream),
					respond: func(_ int) (*http.Response, error) {
						return preContentSSEResponse(io.NopCloser(strings.NewReader(body))), nil
					},
					afterRequest: func(gateway *service.OpenAIGatewayService) {
						metrics = gateway.SnapshotOpenAIAccountSchedulerMetrics()
					},
				})
				require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
				require.Equal(t, 1, upstream.calls())
				require.Zero(t, metrics.AccountSwitchTotal)
				require.Contains(t, rec.Body.String(), fmt.Sprintf(`"stop_reason":%q`, tt.wantStop))
				require.Contains(t, rec.Body.String(), `"input_tokens":3`)
				if tt.wantCode != "" {
					require.Contains(t, rec.Body.String(), fmt.Sprintf(`"error":{"code":%q}`, tt.wantCode))
					require.Zero(t, metrics.RuntimeStatsAccountCount)
				} else {
					require.NotContains(t, rec.Body.String(), `"error":`)
					require.Equal(t, 1, metrics.RuntimeStatsAccountCount, "ordinary selected terminal retains the original scheduler report")
				}
			})
		}
	}
}

func TestOpenAIPolicyRejectionLiveClientErrorContract(t *testing.T) {
	for _, code := range []string{"invalid_prompt", "server_error"} {
		t.Run(code, func(t *testing.T) {
			gin.SetMode(gin.TestMode)
			rec := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(rec)
			c.Request = httptest.NewRequest(http.MethodPost, "/v1/live", nil)
			failure := &service.UpstreamFailoverError{StatusCode: http.StatusBadGateway, ResponseBody: []byte(`{"error":{"code":"` + code + `","message":"Please try again..."}}`)}
			(&OpenAIGatewayHandler{}).writeLiveCreateError(c, failure)
			require.Equal(t, http.StatusBadGateway, rec.Code)
			want := `{"error":{"message":"Live upstream request failed","type":"api_error"}}`
			if code == "invalid_prompt" {
				want = `{"error":{"message":"Live upstream request failed","type":"api_error","code":"invalid_prompt"}}`
			}
			require.JSONEq(t, want, rec.Body.String())
		})
	}
}
