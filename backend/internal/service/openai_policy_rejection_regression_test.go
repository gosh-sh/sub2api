//go:build unit

package service

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/Wei-Shaw/sub2api/internal/model"
	"github.com/gin-gonic/gin"
	"github.com/gorilla/websocket"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func TestOpenAIPolicyRejectionPairedFailedTerminalPreservesCode(t *testing.T) {
	body := `data: {"type":"response.output_text.delta","delta":"partial"}` + "\n\n" +
		`data: {"type":"error","error":{"code":"bio_policy","message":"Blocked"}}` + "\n\n" +
		`data: {"type":"response.failed","response":{"status":"failed","error":{"code":"server_error","message":"Generation failed"}}}` + "\n\n"
	for _, passthrough := range []bool{false, true} {
		c, rec := newOpenAIUpstreamErrorTestContext(t)
		svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
		account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
		resp := &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
		if passthrough {
			_, err := svc.handleStreamingResponsePassthrough(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
			require.Error(t, err)
		} else {
			_, err := svc.handleStreamingResponse(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
			require.Error(t, err)
		}
		got := rec.Body.String()
		require.Contains(t, got, "partial")
		require.Contains(t, got, `"code":"bio_policy"`)
		require.Contains(t, got, `"message":"Generation failed"`)
		require.NotContains(t, got, `"code":"server_error"`)
		require.Equal(t, "bio_policy", OpenAIPolicyRejection(c))
		require.Equal(t, http.StatusOK, rec.Code)
	}
}

func TestOpenAIPolicyRejectionClearedOnSuccessfulTerminal(t *testing.T) {
	body := `data: {"type":"error","error":{"code":"bio_policy","message":"Blocked"}}` +
		"\n\n" + `data: {"type":"response.completed","response":{"id":"resp_recovered","status":"completed","output":[],"usage":{"input_tokens":7,"output_tokens":3}}}` + "\n\n"
	c, rec := newOpenAIUpstreamErrorTestContext(t)
	svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
	resp := &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
	account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	_, err := svc.handleStreamingResponse(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
	require.NoError(t, err)
	require.Contains(t, rec.Body.String(), "response.completed")
	require.NotContains(t, rec.Body.String(), "bio_policy")
	require.Empty(t, OpenAIPolicyRejection(c))
}

func TestOpenAIPolicyRejectionDoesNotContaminateRetriedRequest(t *testing.T) {
	body := []byte(`{"model":"gpt-5.5","stream":false,"truncation":"auto","input":"keep"}`)
	upstream := &httpUpstreamRecorder{responses: []*http.Response{
		newOpenAIRejectedFieldTestResponse(http.StatusBadRequest, `{"error":{"code":"invalid_prompt","message":"Unsupported parameter: 'truncation'.","param":"truncation"}}`),
		newOpenAIRejectedFieldTestResponse(http.StatusBadGateway, `{"error":{"code":"server_error","message":"Upstream temporarily unavailable"}}`),
	}}
	c := newOpenAIRejectedFieldTestContext(body)
	account := newOpenAIRejectedFieldTestAccount()
	_, err := newOpenAIRejectedFieldTestService(upstream).Forward(context.Background(), c, account, body)
	require.Len(t, upstream.bodies, 2)
	require.False(t, gjson.GetBytes(upstream.bodies[1], "truncation").Exists())
	var failoverErr *UpstreamFailoverError
	require.ErrorAs(t, err, &failoverErr)
	StopOpenAIPolicyFailover(c, account, failoverErr)
	require.Equal(t, "server_error", extractUpstreamErrorCode(failoverErr.ResponseBody))
	require.Empty(t, failoverErr.OpenAIPolicyCode)
	require.True(t, failoverErr.ShouldRetryNextAccount())
	require.True(t, failoverErr.ShouldReportAccountScheduleFailure())
}

func TestOpenAIPolicyRejectionIncompleteNeutralInBothRepresentations(t *testing.T) {
	data := `{"type":"response.incomplete","response":{"id":"resp_x","object":"response","status":"incomplete","incomplete_details":{"reason":"content_filter"},"output":[],"usage":{"input_tokens":5,"output_tokens":1}}}`
	body := "event: response.incomplete\ndata: " + data + "\n\n"
	svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
	account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	for _, passthrough := range []bool{false, true} {
		for _, stream := range []bool{false, true} {
			c, rec := newOpenAIUpstreamErrorTestContext(t)
			resp := &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
			if stream {
				if passthrough {
					_, err := svc.handleStreamingResponsePassthrough(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
					require.NoError(t, err)
				} else {
					_, err := svc.handleStreamingResponse(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
					require.NoError(t, err)
				}
				require.Contains(t, rec.Body.String(), `"reason":"content_filter"`)
			} else {
				if passthrough {
					_, err := svc.handlePassthroughSSEToJSON(resp, c, account, []byte(body), "gpt-5", "gpt-5")
					require.NoError(t, err)
				} else {
					_, err := svc.handleSSEToJSON(resp, c, account, []byte(body), "gpt-5", "gpt-5")
					require.NoError(t, err)
				}
				require.Equal(t, "content_filter", gjson.Get(rec.Body.String(), "incomplete_details.reason").String())
			}
			require.Equal(t, 200, rec.Code)
			require.Equal(t, "content_filter", OpenAIPolicyRejection(c), "passthrough=%t stream=%t", passthrough, stream)
		}
	}
}

func TestOpenAIPolicyRejectionOrdinaryIncompleteSupersedesEarlierError(t *testing.T) {
	svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
	account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	for _, passthrough := range []bool{false, true} {
		for _, reason := range []string{"max_output_tokens", "content_filter"} {
			body := []byte("data: " + `{"type":"error","error":{"code":"invalid_prompt","message":"Please try again..."}}` + "\n\n" +
				"data: " + `{"type":"response.incomplete","response":{"id":"resp_x","status":"incomplete","output":[],"incomplete_details":{"reason":"` + reason + `"},"usage":{"input_tokens":3,"output_tokens":2}}}` + "\n\n")
			c, rec := newOpenAIUpstreamErrorTestContext(t)
			resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}}
			if passthrough {
				result, err := svc.handlePassthroughSSEToJSON(resp, c, account, body, "gpt-5", "gpt-5")
				require.NoError(t, err)
				require.Equal(t, 3, result.OpenAIUsage.InputTokens)
				require.Equal(t, 2, result.OpenAIUsage.OutputTokens)
			} else {
				result, err := svc.handleSSEToJSON(resp, c, account, body, "gpt-5", "gpt-5")
				require.NoError(t, err)
				require.Equal(t, 3, result.OpenAIUsage.InputTokens)
				require.Equal(t, 2, result.OpenAIUsage.OutputTokens)
			}
			require.Equal(t, http.StatusOK, rec.Code)
			require.Equal(t, "incomplete", gjson.Get(rec.Body.String(), "status").String())
			require.Equal(t, reason, gjson.Get(rec.Body.String(), "incomplete_details.reason").String())
			if reason == "content_filter" {
				require.Equal(t, "content_filter", OpenAIPolicyRejection(c))
			} else {
				require.Empty(t, OpenAIPolicyRejection(c), "last ordinary terminal must retain standard scheduler reporting")
			}
		}
	}
}

func TestOpenAIPolicyRejectionOrdinaryIncompleteSupersedesNamedErrorInCompatBuffer(t *testing.T) {
	for _, reason := range []string{"max_output_tokens", "content_filter"} {
		body := "event: error\ndata: " + `{"type":"invalid_request_error","code":"invalid_prompt"}` + "\n\n" +
			"data: " + `{"type":"response.incomplete","response":{"id":"resp_x","status":"incomplete","output":[],"incomplete_details":{"reason":"` + reason + `"},"usage":{"input_tokens":3,"output_tokens":2}}}` + "\n\n"
		c, _ := newOpenAIUpstreamErrorTestContext(t)
		svc := &OpenAIGatewayService{cfg: &config.Config{}}
		account := &Account{Platform: PlatformOpenAI}
		resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
		result, usage, _, _, err := svc.readOpenAICompatBufferedTerminal(resp, c, account, "test", "")
		require.NoError(t, err)
		require.Equal(t, "incomplete", result.Status)
		require.Equal(t, reason, result.IncompleteDetails.Reason)
		require.Equal(t, 3, usage.InputTokens)
		if reason == "content_filter" {
			require.Equal(t, reason, OpenAIPolicyRejection(c))
		} else {
			require.Empty(t, OpenAIPolicyRejection(c))
		}
	}
}

func TestOpenAIPolicyRejectionSuppressedIncompleteKeepsEarlierBareError(t *testing.T) {
	body := `data: {"type":"response.output_text.delta","delta":"partial"}` + "\n\n" +
		`data: {"type":"error","error":{"code":"invalid_prompt","message":"Please try again..."}}` + "\n\n" +
		`data: {"type":"response.incomplete","response":{"id":"resp_x","status":"incomplete","output":[],"incomplete_details":{"reason":"max_output_tokens"}}}` + "\n\n"
	for _, passthrough := range []bool{false, true} {
		c, rec := newOpenAIUpstreamErrorTestContext(t)
		svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
		account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
		resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
		if passthrough {
			_, err := svc.handleStreamingResponsePassthrough(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
			require.Error(t, err)
		} else {
			_, err := svc.handleStreamingResponse(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
			require.Error(t, err)
		}
		require.Equal(t, http.StatusOK, rec.Code)
		require.Contains(t, rec.Body.String(), "response.failed")
		require.Contains(t, rec.Body.String(), `"code":"invalid_prompt"`)
		require.NotContains(t, rec.Body.String(), "max_output_tokens")
		require.Equal(t, "invalid_prompt", OpenAIPolicyRejection(c))
	}
}

func TestOpenAIPolicyRejectionSyntheticImagesTextKeepsOldRating(t *testing.T) {
	synthetic := openAIImagesTextFallbackErrorForText("I can describe the content policy.")
	require.NotNil(t, synthetic)
	require.Equal(t, "content_policy_violation", synthetic.Code)
	require.False(t, synthetic.SynthesizedFromModelText)
	c, _ := newOpenAIUpstreamErrorTestContext(t)
	account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	svc := &OpenAIGatewayService{cfg: &config.Config{}}
	_ = svc.handleOpenAIImagesOAuthResponseError(context.Background(), c, account, "gpt-5", "", nil, c.Writer.Size(), synthetic)
	require.Empty(t, OpenAIPolicyRejection(c))
	structured := openAIImagesUpstreamErrorFromSSEPayload([]byte(`{"type":"error","error":{"code":"content_policy_violation","message":"Blocked","type":"image_generation_user_error"}}`))
	require.NotNil(t, structured)
	_ = svc.handleOpenAIImagesOAuthResponseError(context.Background(), c, account, "gpt-5", "", nil, c.Writer.Size(), structured)
	require.Equal(t, "content_policy_violation", OpenAIPolicyRejection(c))
}

func TestOpenAIPolicyRejectionConfiguredCooldownKeepsExhaustedResponsePath(t *testing.T) {
	body := []byte(`{"error":{"code":"bio_policy","message":"Blocked by bio policy"}}`)
	repo := &tempUnschedScopeRepoStub{}
	rl := &RateLimitService{accountRepo: repo}
	account := newTempUnschedScopeAccount("", map[string]any{"error_code": float64(400), "keywords": []any{"bio policy"}})
	svc := &OpenAIGatewayService{cfg: &config.Config{}, rateLimitService: rl}
	c, _ := newOpenAIUpstreamErrorTestContext(t)
	resp := newOpenAIUpstreamErrorResponse(400, string(body))
	require.False(t, svc.shouldFailoverOpenAIUpstreamResponse(account, 400, "Blocked by bio policy", body))
	err := svc.failoverOpenAIUpstreamHTTPError(context.Background(), c, account, resp, body, "Blocked by bio policy", "gpt-5.4")
	require.NotNil(t, err)
	require.Equal(t, 400, err.StatusCode)
	require.Equal(t, "bio_policy", err.OpenAIPolicyCode)
	require.False(t, err.ShouldRetryNextAccount())
	require.False(t, err.ShouldReportAccountScheduleFailure())
	require.Empty(t, repo.modelRateLimitCalls)
	require.Zero(t, repo.tempCalls)
	require.Zero(t, repo.errorCalls)
}

func TestOpenAIPolicyRejectionWSBridgeKeepsOriginalFailoverPath(t *testing.T) {
	c, _ := newOpenAIUpstreamErrorTestContext(t)
	upstream := &httpUpstreamRecorder{resp: &http.Response{
		StatusCode: http.StatusBadGateway, Header: make(http.Header),
		Body: io.NopCloser(strings.NewReader(`{"error":{"code":"bio_policy","message":"Blocked"}}`)),
	}}
	svc := &OpenAIGatewayService{cfg: &config.Config{}, httpUpstream: upstream}
	account := &Account{ID: 9, Platform: PlatformOpenAI, Type: AccountTypeAPIKey, Concurrency: 1}
	payload := []byte(`{"type":"response.create","model":"gpt-5","input":"hi"}`)
	var writes [][]byte
	_, err := svc.proxyOpenAIWSHTTPBridgeTurn(context.Background(), c, account, "sk-test", payload, len(payload),
		"gpt-5", "", "", "", "", 1, nil, func(message []byte) error {
			writes = append(writes, message)
			return nil
		})
	var failure *UpstreamFailoverError
	require.ErrorAs(t, err, &failure)
	require.Equal(t, http.StatusBadGateway, failure.StatusCode)
	require.Equal(t, "bio_policy", failure.OpenAIPolicyCode)
	require.False(t, failure.ShouldRetryNextAccount())
	require.Empty(t, writes)
}

func TestOpenAIPolicyRejectionWSReconnectRetainsExistingRecovery(t *testing.T) {
	gin.SetMode(gin.TestMode)
	var attempts atomic.Int32
	upgrader := websocket.Upgrader{CheckOrigin: func(r *http.Request) bool { return true }}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			t.Error(err)
			return
		}
		defer conn.Close()
		var request map[string]any
		if err := conn.ReadJSON(&request); err != nil {
			t.Error(err)
			return
		}
		if attempts.Add(1) == 1 {
			_ = conn.WriteJSON(map[string]any{"type": "error", "error": map[string]any{"type": "server_error", "code": "invalid_prompt", "message": "Please try again..."}})
			return
		}
		_ = conn.WriteJSON(map[string]any{"type": "response.completed", "response": map[string]any{
			"id": "resp_ws_recovered", "model": "gpt-5.3-codex", "usage": map[string]any{"input_tokens": 1, "output_tokens": 1},
		}})
	}))
	defer server.Close()
	cfg := &config.Config{}
	cfg.Security.URLAllowlist.AllowInsecureHTTP = true
	cfg.Gateway.OpenAIWS.Enabled = true
	cfg.Gateway.OpenAIWS.OAuthEnabled = true
	cfg.Gateway.OpenAIWS.APIKeyEnabled = true
	cfg.Gateway.OpenAIWS.ResponsesWebsocketsV2 = true
	svc := &OpenAIGatewayService{cfg: cfg, openaiWSResolver: NewOpenAIWSProtocolResolver(cfg), toolCorrector: NewCodexToolCorrector()}
	account := &Account{ID: 91, Platform: PlatformOpenAI, Type: AccountTypeAPIKey, Concurrency: 1,
		Credentials: map[string]any{"api_key": "sk-test", "base_url": server.URL}, Extra: map[string]any{"responses_websockets_v2_enabled": true}}
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	c.Request = httptest.NewRequest(http.MethodPost, "/openai/v1/responses", nil)
	c.Request.Header.Set("User-Agent", "custom-client/1.0")
	result, err := svc.Forward(context.Background(), c, account, []byte(`{"model":"gpt-5.3-codex","stream":false,"input":"hello"}`))
	require.NoError(t, err)
	require.Equal(t, int32(2), attempts.Load())
	require.Equal(t, "resp_ws_recovered", result.RequestID)
	require.Empty(t, OpenAIPolicyRejection(c))
}

func TestOpenAIPolicyRejectionContextWindowKeepsOriginal400(t *testing.T) {
	for _, code := range []string{"invalid_prompt", "context_length_exceeded"} {
		t.Run(code, func(t *testing.T) {
			repo := &tempUnschedScopeRepoStub{}
			svc := &OpenAIGatewayService{cfg: &config.Config{}, rateLimitService: &RateLimitService{accountRepo: repo}}
			account := newTempUnschedScopeAccount("", map[string]any{"error_code": float64(400), "keywords": []any{"context window"}})
			body := `{"error":{"code":"` + code + `","type":"invalid_request_error","message":"Your input exceeds the context window of this model."}}`
			c, rec := newOpenAIUpstreamErrorTestContext(t)
			require.True(t, isOpenAIContextWindowError("", []byte(body)))
			require.False(t, svc.shouldFailoverOpenAIUpstreamResponse(account, http.StatusBadRequest, "", []byte(body)))
			_, err := svc.handleErrorResponse(context.Background(), newOpenAIUpstreamErrorResponse(http.StatusBadRequest, body), c, account, []byte(`{"model":"gpt-5.4","input":"hello"}`), "gpt-5.4")
			require.Error(t, err)
			var failure *UpstreamFailoverError
			require.False(t, errors.As(err, &failure))
			require.Equal(t, http.StatusBadRequest, rec.Code)
			require.Equal(t, code, gjson.Get(rec.Body.String(), "error.code").String())
			require.Equal(t, "Your input exceeds the context window of this model.", gjson.Get(rec.Body.String(), "error.message").String())
			require.Empty(t, repo.modelRateLimitCalls)
			require.Zero(t, repo.tempCalls)
			if code == "invalid_prompt" {
				require.Equal(t, code, OpenAIPolicyRejection(c))
			} else {
				require.Empty(t, OpenAIPolicyRejection(c))
			}
		})
	}
}

func TestOpenAIPolicyRejectionExplicitTerminalRateLimitSupersedesBareError(t *testing.T) {
	body := `data: {"type":"error","error":{"code":"bio_policy","message":"Blocked"}}` + "\n\n" +
		`data: {"type":"response.failed","response":{"status":"failed","error":{"code":"rate_limit_exceeded","type":"rate_limit_error","message":"Rate limit reached"}}}` + "\n\n"
	outerRateLimit := strings.Replace(body, `"type":"response.failed"`, `"type":"response.failed","code":"rate_limit_exceeded"`, 1)
	outerRateLimit = strings.Replace(outerRateLimit, `"code":"rate_limit_exceeded","type":"rate_limit_error"`, `"code":"server_error","type":"rate_limit_error"`, 1)
	for _, body := range []string{body, strings.Replace(body, `"type":"response.failed"`, `"type":"response.failed","code":"bio_policy"`, 1), outerRateLimit} {
		for _, passthrough := range []bool{false, true} {
			for _, stream := range []bool{false, true} {
				c, _ := newOpenAIUpstreamErrorTestContext(t)
				svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
				account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
				resp := &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
				var err error
				if stream {
					if passthrough {
						_, err = svc.handleStreamingResponsePassthrough(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
					} else {
						_, err = svc.handleStreamingResponse(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
					}
				} else if passthrough {
					_, err = svc.handlePassthroughSSEToJSON(resp, c, account, []byte(body), "gpt-5", "gpt-5")
				} else {
					_, err = svc.handleSSEToJSON(resp, c, account, []byte(body), "gpt-5", "gpt-5")
				}
				var failure *UpstreamFailoverError
				require.ErrorAs(t, err, &failure, "stream=%t passthrough=%t", stream, passthrough)
				StopOpenAIPolicyFailover(c, account, failure)
				require.Equal(t, http.StatusTooManyRequests, failure.StatusCode)
				require.Empty(t, OpenAIPolicyRejection(c))
				require.Empty(t, failure.OpenAIPolicyCode)
				require.True(t, failure.ShouldRetryNextAccount())
				require.True(t, failure.ShouldReportAccountScheduleFailure())
			}
		}
	}
}

func TestOpenAIPolicyRejectionRecognizesExistingCyberCodeCasing(t *testing.T) {
	for _, code := range []string{"cyber_policy", "CYBER_POLICY", "Cyber_Policy"} {
		t.Run(code, func(t *testing.T) {
			body := `{"error":{"code":"` + code + `","message":"Blocked by cyber policy"}}`
			c, rec := newOpenAIUpstreamErrorTestContext(t)
			svc := &OpenAIGatewayService{cfg: &config.Config{}}
			account := newOpenAIUpstreamErrorTestAccount()
			_, err := svc.handleErrorResponse(context.Background(), newOpenAIUpstreamErrorResponse(http.StatusBadRequest, body), c, account, nil)
			require.Error(t, err)
			require.NotNil(t, GetOpsCyberPolicy(c))
			require.Equal(t, code, OpenAIPolicyRejection(c))
			require.Equal(t, http.StatusBadRequest, rec.Code)
			require.Equal(t, code, gjson.Get(rec.Body.String(), "error.code").String())
			failure := svc.newOpenAIAccountFailoverError(account, http.StatusBadGateway, nil, []byte(body), "Blocked", false, false)
			require.Equal(t, code, failure.OpenAIPolicyCode)
			require.False(t, failure.ShouldReportAccountScheduleFailure())
			require.False(t, failure.ShouldRetryNextAccount())
			require.Empty(t, openAIPolicyRejectionCode(&Account{Platform: PlatformGrok}, []byte(body)))
		})
	}
}

func TestOpenAIPolicyRejectionNamedSSEFrameKeepsOriginalResponse(t *testing.T) {
	tests := []struct {
		name, body, code string
		incomplete       bool
	}{
		{"error_name", "event: error\ndata: " + `{"type":"invalid_request_error","code":"invalid_prompt","message":"Please try again..."}` + "\n\n", "invalid_prompt", false},
		{"incomplete_name", "event: response.incomplete\ndata: " + `{"response":{"id":"r","status":"incomplete","incomplete_details":{"reason":"content_filter"},"output":[],"usage":{"input_tokens":3,"output_tokens":0}}}` + "\n\n", "content_filter", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			for _, passthrough := range []bool{false, true} {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
				account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}}
				if passthrough {
					_, err := svc.handlePassthroughSSEToJSON(resp, c, account, []byte(tt.body), "gpt-5", "gpt-5")
					require.NoError(t, err)
				} else {
					_, err := svc.handleSSEToJSON(resp, c, account, []byte(tt.body), "gpt-5", "gpt-5")
					require.NoError(t, err)
				}
				require.Equal(t, http.StatusOK, rec.Code)
				require.Equal(t, tt.code, OpenAIPolicyRejection(c))
				if tt.incomplete {
					require.Equal(t, tt.code, gjson.Get(rec.Body.String(), "incomplete_details.reason").String())
				} else {
					require.Equal(t, tt.body, rec.Body.String(), "existing raw SSE envelope must be preserved")
				}
			}
		})
	}
}

func TestOpenAIPolicyRejectionRawChatNamedErrorPreservesStream(t *testing.T) {
	body := "event: error\ndata: " + `{"type":"invalid_request_error","code":"invalid_prompt","message":"Please try again..."}` + "\n\ndata: [DONE]\n\n"
	c, rec := newOpenAIUpstreamErrorTestContext(t)
	svc := &OpenAIGatewayService{cfg: &config.Config{}}
	account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeAPIKey}
	resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
	_, _ = svc.streamRawChatCompletions(c, resp, account, "gpt-5", "gpt-5", "gpt-5", nil, nil, time.Now(), 0)
	require.Contains(t, rec.Body.String(), `"code":"invalid_prompt"`)
	require.Contains(t, rec.Body.String(), "event: error")
	require.Equal(t, http.StatusOK, rec.Code)
	require.Equal(t, "invalid_prompt", OpenAIPolicyRejection(c))
}

func TestOpenAIPolicyRejectionSelectedChatCompatTerminal(t *testing.T) {
	const provisional = "event: error\ndata: " + `{"type":"invalid_request_error","code":"invalid_prompt"}` + "\n\n"
	for _, stream := range []bool{false, true} {
		for _, tt := range []struct {
			terminal, reason, finish, wantCode string
		}{
			{"completed", "", "stop", ""},
			{"incomplete", "max_output_tokens", "length", ""},
			{"incomplete", "content_filter", "content_filter", "content_filter"},
		} {
			t.Run(fmt.Sprintf("stream=%t/%s/%s", stream, tt.terminal, tt.reason), func(t *testing.T) {
				details := ""
				if tt.reason != "" {
					details = fmt.Sprintf(`,"incomplete_details":{"reason":%q}`, tt.reason)
				}
				body := provisional + fmt.Sprintf("data: "+`{"type":"response.%s","response":{"id":"resp_x","object":"response","status":%q,"output":[],"usage":{"input_tokens":3,"output_tokens":2}%s}}`+"\n\n", tt.terminal, tt.terminal, details)
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
				account := &Account{Platform: PlatformOpenAI}
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
				var result *OpenAIForwardResult
				var err error
				if stream {
					result, err = svc.handleChatStreamingResponse(resp, c, account, "gpt-5", "gpt-5", "gpt-5", time.Now(), 0)
				} else {
					result, err = svc.handleChatBufferedStreamingResponse(resp, c, account, "gpt-5", "gpt-5", "gpt-5", time.Now())
				}
				require.NoError(t, err)
				require.Equal(t, http.StatusOK, rec.Code)
				require.Equal(t, tt.wantCode, OpenAIPolicyRejection(c))
				require.Contains(t, rec.Body.String(), fmt.Sprintf(`"finish_reason":%q`, tt.finish))
				require.Equal(t, 3, result.Usage.InputTokens)
				require.Equal(t, 2, result.Usage.OutputTokens)
			})
		}
	}
}

func TestOpenAIPolicyRejectionNamedPreliminaryDoesNotAffectAcceptedNativeTerminal(t *testing.T) {
	const preliminary = "event: error\ndata: " + `{"type":"invalid_request_error","code":"invalid_prompt"}` + "\n\n"
	for _, passthrough := range []bool{false, true} {
		for _, terminal := range []string{"completed", "incomplete"} {
			t.Run(fmt.Sprintf("passthrough=%t/%s", passthrough, terminal), func(t *testing.T) {
				details := ""
				if terminal == "incomplete" {
					details = `,"incomplete_details":{"reason":"max_output_tokens"}`
				}
				body := preliminary + fmt.Sprintf("data: "+`{"type":"response.%s","response":{"id":"resp_x","object":"response","status":%q,"output":[],"usage":{"input_tokens":3,"output_tokens":2}%s}}`+"\n\n", terminal, terminal, details)
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
				account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
				if passthrough {
					_, err := svc.handleStreamingResponsePassthrough(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
					require.NoError(t, err)
				} else {
					_, err := svc.handleStreamingResponse(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
					require.NoError(t, err)
				}
				require.Equal(t, http.StatusOK, rec.Code)
				require.Contains(t, rec.Body.String(), "response."+terminal)
				require.Empty(t, OpenAIPolicyRejection(c))
			})
		}
	}
}

func TestOpenAIPolicyRejectionStructuredErrorsPreservePolicyAndOriginalEnvelope(t *testing.T) {
	cases := []struct {
		name     string
		platform string
		outer    string
		inner    string
		wantCode string
	}{
		{name: "server wrapper", platform: PlatformOpenAI, outer: "invalid_prompt", inner: "server_error", wantCode: "invalid_prompt"},
		{name: "upstream wrapper", platform: PlatformOpenAI, outer: "bio_policy", inner: "upstream_error", wantCode: "bio_policy"},
		{name: "internal wrapper", platform: PlatformOpenAI, outer: "invalid_prompt", inner: "internal_error", wantCode: "invalid_prompt"},
		{name: "missing code", platform: PlatformOpenAI, outer: "invalid_prompt", wantCode: "invalid_prompt"},
		{name: "specific code retained", platform: PlatformOpenAI, outer: "invalid_prompt", inner: "invalid_function_parameters", wantCode: "invalid_function_parameters"},
		{name: "ordinary server error", platform: PlatformOpenAI, inner: "server_error", wantCode: "server_error"},
		{name: "ordinary missing code", platform: PlatformOpenAI},
		{name: "other platform unchanged", platform: PlatformGrok, outer: "invalid_prompt", inner: "server_error", wantCode: "server_error"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			body := fmt.Sprintf(`{"code":%q,"error":{"type":"server_error","code":%q,"message":"Please try again...","param":"input"}}`, tc.outer, tc.inner)
			account := newOpenAIUpstreamErrorTestAccount()
			account.Platform = tc.platform
			for _, transport := range []string{"responses", "passthrough", "images"} {
				t.Run(transport, func(t *testing.T) {
					c, rec := newOpenAIUpstreamErrorTestContext(t)
					svc := &OpenAIGatewayService{cfg: &config.Config{}}
					var err error
					var wantStatus int
					switch transport {
					case "responses":
						wantStatus = http.StatusBadRequest
						_, err = svc.handleErrorResponse(context.Background(), newOpenAIUpstreamErrorResponse(http.StatusBadRequest, body), c, account, nil)
					case "passthrough":
						wantStatus = http.StatusTeapot
						rule := newNonFailoverPassthroughRule(http.StatusBadGateway, "Please try again", wantStatus, "unused")
						rule.PassthroughBody = true
						ruleSvc := &ErrorPassthroughService{}
						ruleSvc.setLocalCache([]*model.ErrorPassthroughRule{rule})
						BindErrorPassthroughService(c, ruleSvc)
						err = svc.handleErrorResponsePassthrough(context.Background(), newOpenAIUpstreamErrorResponse(http.StatusBadGateway, body), c, account, nil, []byte(body))
					case "images":
						wantStatus = http.StatusBadGateway
						_, err = svc.handleOpenAIImagesErrorResponse(context.Background(), newOpenAIUpstreamErrorResponse(http.StatusBadGateway, body), c, account)
					}
					require.Error(t, err)
					require.Equal(t, wantStatus, rec.Code)
					got := rec.Body.String()
					require.Equal(t, "server_error", gjson.Get(got, "error.type").String())
					require.Equal(t, "Please try again...", gjson.Get(got, "error.message").String())
					require.Equal(t, "input", gjson.Get(got, "error.param").String())
					if tc.wantCode == "" {
						require.False(t, gjson.Get(got, "error.code").Exists())
					} else {
						require.Equal(t, tc.wantCode, gjson.Get(got, "error.code").String())
					}
				})
			}
		})
	}
}

func TestOpenAIPolicyRejectionSSEPassthroughRuleKeepsExistingStatusAndAddsCode(t *testing.T) {
	for _, passthrough := range []bool{false, true} {
		for _, code := range []string{"bio_policy", "invalid_function_parameters"} {
			t.Run(fmt.Sprintf("passthrough=%t/%s", passthrough, code), func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				rule := newNonFailoverPassthroughRule(http.StatusBadRequest, "Blocked", http.StatusTeapot, "Configured rejection")
				ruleSvc := &ErrorPassthroughService{}
				ruleSvc.setLocalCache([]*model.ErrorPassthroughRule{rule})
				BindErrorPassthroughService(c, ruleSvc)
				svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
				account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
				body := "event: response.failed\ndata: " + fmt.Sprintf(`{"type":"response.failed","response":{"id":"resp_x","status":"failed","error":{"type":"invalid_request_error","code":%q,"message":"Blocked"}}}`, code) + "\n\n"
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
				var err error
				if passthrough {
					_, err = svc.handleStreamingResponsePassthrough(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
				} else {
					_, err = svc.handleStreamingResponse(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
				}
				require.Error(t, err)
				var failure *UpstreamFailoverError
				require.False(t, errors.As(err, &failure))
				require.Equal(t, http.StatusTeapot, rec.Code)
				require.Equal(t, "Configured rejection", gjson.Get(rec.Body.String(), "error.message").String())
				require.Equal(t, "upstream_error", gjson.Get(rec.Body.String(), "error.type").String())
				if code == "bio_policy" {
					require.Equal(t, code, OpenAIPolicyRejection(c))
					require.Equal(t, code, gjson.Get(rec.Body.String(), "error.code").String())
				} else {
					require.Empty(t, OpenAIPolicyRejection(c))
					require.False(t, gjson.Get(rec.Body.String(), "error.code").Exists())
				}
			})
		}
	}
}

func TestOpenAIPolicyRejectionSuppressedPolicyIncompleteKeepsSelectedOrdinaryError(t *testing.T) {
	for _, transport := range []string{"native", "passthrough", "ws_http_bridge"} {
		for _, named := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/named=%t", transport, named), func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
				account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth, Concurrency: 1}
				body := `data: {"type":"response.output_text.delta","delta":"partial"}` + "\n\n" +
					`data: {"type":"error","error":{"code":"server_error","message":"Generation failed"}}` + "\n\n"
				if named {
					body += "event: response.incomplete\n"
				}
				body += `data: {"type":"response.incomplete","response":{"id":"resp_x","status":"incomplete","output":[],"incomplete_details":{"reason":"content_filter"}}}` + "\n\n"
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
				var err error
				var output string
				switch transport {
				case "passthrough":
					_, err = svc.handleStreamingResponsePassthrough(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
				case "native":
					_, err = svc.handleStreamingResponse(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
				case "ws_http_bridge":
					svc.httpUpstream = &httpUpstreamRecorder{resp: resp}
					payload := []byte(`{"type":"response.create","model":"gpt-5","input":"hi"}`)
					_, err = svc.proxyOpenAIWSHTTPBridgeTurn(context.Background(), c, account, "sk-test", payload, len(payload), "gpt-5", "", "", "", "", 2, nil, func(message []byte) error {
						output += string(message) + "\n"
						return nil
					})
				}
				if transport != "ws_http_bridge" {
					require.Equal(t, http.StatusOK, rec.Code)
					output = rec.Body.String()
				}
				require.Error(t, err)
				require.Contains(t, output, "response.failed")
				require.Contains(t, output, "Generation failed")
				require.Contains(t, output, `"code":"server_error"`)
				require.NotContains(t, output, "response.incomplete")
				require.NotContains(t, output, "content_filter")
				require.Empty(t, OpenAIPolicyRejection(c))
			})
		}
	}
}

func TestOpenAIPolicyRejectionImagesSSEWrapperUsesOriginalStatusAndStopsFailover(t *testing.T) {
	for _, stream := range []bool{false, true} {
		for _, tc := range []struct{ name, outerCode, wantPolicy string }{
			{"policy", "invalid_prompt", "invalid_prompt"},
			{"ordinary", "", ""},
		} {
			t.Run(fmt.Sprintf("stream=%t/%s", stream, tc.name), func(t *testing.T) {
				gin.SetMode(gin.TestMode)
				body := []byte(fmt.Sprintf(`{"model":"gpt-image-1","prompt":"draw a cat","response_format":"b64_json","stream":%t}`, stream))
				req := httptest.NewRequest(http.MethodPost, "/v1/images/generations", bytes.NewReader(body))
				req.Header.Set("Content-Type", "application/json")
				rec := httptest.NewRecorder()
				c, _ := gin.CreateTestContext(rec)
				c.Request = req
				raw := fmt.Sprintf(`{"type":"error","code":%q,"error":{"type":"server_error","code":"server_error","message":"Please try again..."}}`, tc.outerCode)
				svc := &OpenAIGatewayService{httpUpstream: &httpUpstreamRecorder{resp: &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader("data: " + raw + "\n\n"))}}}
				parsed, err := svc.ParseOpenAIImagesRequest(c, body)
				require.NoError(t, err)
				account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth, Credentials: map[string]any{"access_token": "token-123"}}
				_, err = svc.ForwardImages(context.Background(), c, account, body, parsed, "")
				var failure *UpstreamFailoverError
				require.ErrorAs(t, err, &failure)
				require.Equal(t, http.StatusBadGateway, failure.StatusCode)
				require.False(t, c.Writer.Written())
				require.Empty(t, rec.Body.String())
				// The old error body still drives HTTP status and configured passthrough rules.
				require.Equal(t, "server_error", gjson.GetBytes(failure.ResponseBody, "error.code").String())
				require.Equal(t, tc.wantPolicy, OpenAIPolicyRejection(c))
				require.Equal(t, tc.wantPolicy, failure.OpenAIPolicyCode)
				require.Equal(t, tc.wantPolicy == "", failure.ShouldRetryNextAccount())
				require.Equal(t, tc.wantPolicy == "", failure.ShouldReportAccountScheduleFailure())
			})
		}
	}
}

func TestOpenAIPolicyRejectionImagesSSEAfterPartialPreservesErrorEnvelope(t *testing.T) {
	for _, outerCode := range []string{"invalid_prompt", ""} {
		t.Run(outerCode, func(t *testing.T) {
			c, rec := newOpenAIUpstreamErrorTestContext(t)
			account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
			svc := &OpenAIGatewayService{}
			body := `data: {"type":"response.image_generation_call.partial_image","partial_image_b64":"cGFydGlhbA==","partial_image_index":0,"output_format":"png"}` + "\n\n" +
				"data: " + fmt.Sprintf(`{"type":"error","code":%q,"error":{"type":"server_error","code":"server_error","message":"Generation failed"}}`, outerCode) + "\n\n"
			resp := &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(body))}
			_, _, _, _, err := svc.handleOpenAIImagesOAuthStreamingResponse(resp, c, time.Now(), "b64_json", "image_generation", "gpt-image-1", account)
			require.Error(t, err)
			require.Equal(t, http.StatusOK, rec.Code)
			require.Contains(t, rec.Body.String(), "image_generation.partial_image")
			require.Contains(t, rec.Body.String(), `"type":"server_error"`)
			require.Contains(t, rec.Body.String(), `"message":"Generation failed"`)
			wantCode := outerCode
			if wantCode == "" {
				wantCode = "server_error"
			}
			require.Contains(t, rec.Body.String(), `"code":"`+wantCode+`"`)
			require.Equal(t, outerCode, OpenAIPolicyRejection(c))
		})
	}
}

func TestOpenAIPolicyRejectionImagesStreamingIncompletePreservesOriginalOutcome(t *testing.T) {
	for _, reason := range []string{"content_filter", "max_output_tokens"} {
		for _, completes := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/completes=%t", reason, completes), func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
				svc := &OpenAIGatewayService{}
				body := "data: " + fmt.Sprintf(`{"type":"response.incomplete","response":{"id":"resp_image","status":"incomplete","output":[],"incomplete_details":{"reason":%q}}}`, reason) + "\n\n"
				if completes {
					body += `data: {"type":"response.completed","response":{"id":"resp_image","status":"completed","output":[{"type":"image_generation_call","id":"img_1","result":"aW1hZ2U="}]}}` + "\n\n"
				}
				resp := &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(body))}
				_, count, _, _, err := svc.handleOpenAIImagesOAuthStreamingResponse(resp, c, time.Now(), "b64_json", "image_generation", "gpt-image-1", account)
				require.Equal(t, http.StatusOK, rec.Code)
				if completes {
					require.NoError(t, err)
					require.Equal(t, 1, count)
					require.Empty(t, OpenAIPolicyRejection(c))
					require.Contains(t, rec.Body.String(), "image_generation.completed")
					return
				}
				require.ErrorContains(t, err, "stream disconnected before image generation completed")
				require.Contains(t, rec.Body.String(), `"type":"upstream_error"`)
				require.Contains(t, rec.Body.String(), `"message":"stream disconnected before image generation completed"`)
				if reason == "content_filter" {
					require.Equal(t, reason, OpenAIPolicyRejection(c))
					require.Contains(t, rec.Body.String(), `"code":"content_filter"`)
				} else {
					require.Empty(t, OpenAIPolicyRejection(c))
					require.NotContains(t, rec.Body.String(), `"code":`)
				}
			})
		}
	}
}

func TestOpenAIPolicyRejectionDirectImagesSSEWrapperPreservesExistingOutcome(t *testing.T) {
	for _, tc := range []struct{ name, code, wantCode string }{
		{"policy", "invalid_prompt", "invalid_prompt"},
		{"ordinary", "", "server_error"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, rec := newOpenAIUpstreamErrorTestContext(t)
			svc := &OpenAIGatewayService{}
			account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
			parsed := &OpenAIImagesRequest{Model: "gpt-image-2", ResponseFormat: "b64_json"}
			body := `data: {"type":"image_generation.completed","b64_json":"AA=="}` + "\n\n" +
				"data: " + fmt.Sprintf(`{"type":"error","code":%q,"error":{"type":"server_error","code":"server_error","message":"Generation failed"}}`, tc.code) + "\n\n"
			resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
			_, count, _, _, err := svc.handleOpenAIImagesStreamingResponse(resp, c, time.Now(), parsed, account)
			require.Error(t, err)
			require.Equal(t, 1, count)
			require.Equal(t, http.StatusOK, rec.Code)
			require.Contains(t, rec.Body.String(), `"type":"image_generation.completed"`)
			require.Contains(t, rec.Body.String(), `"message":"Generation failed"`)
			var outgoingCode string
			forEachOpenAISSEDataPayload(rec.Body.String(), func(data []byte) {
				if gjson.GetBytes(data, "type").String() == "error" {
					outgoingCode = gjson.GetBytes(data, "error.code").String()
				}
			})
			require.Equal(t, tc.wantCode, outgoingCode)
			require.Equal(t, tc.code, OpenAIPolicyRejection(c))
		})
	}
}

func TestOpenAIPolicyRejectionImagesSSEClientErrorKeeps400AndMessage(t *testing.T) {
	c, rec := newOpenAIUpstreamErrorTestContext(t)
	svc := &OpenAIGatewayService{}
	account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	body := `data: {"type":"error","code":"invalid_prompt","error":{"type":"invalid_request_error","code":"server_error","message":"Rejected","param":"input"}}` + "\n\n"
	resp := &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(body))}
	_, _, _, err := svc.handleOpenAIImagesOAuthNonStreamingResponse(resp, c, "b64_json", "gpt-image-1", account)
	var upstreamErr *OpenAIImagesUpstreamError
	require.ErrorAs(t, err, &upstreamErr)
	require.Equal(t, "server_error", upstreamErr.Code)
	require.Equal(t, http.StatusBadRequest, rec.Code)
	require.JSONEq(t, `{"error":{"code":"invalid_prompt","type":"invalid_request_error","message":"Rejected","param":"input"}}`, rec.Body.String())
	require.Equal(t, "invalid_prompt", OpenAIPolicyRejection(c))
}

func TestOpenAIPolicyRejectionImagesOAuthFlatErrorPreservesExistingOutcome(t *testing.T) {
	for _, stream := range []bool{false, true} {
		for _, tc := range []struct{ name, code, tail, wantCode string }{
			{"flat policy", "invalid_prompt", "", "invalid_prompt"},
			{"flat ordinary", "server_error", "", ""},
			{"paired generic", "invalid_prompt", `data: {"type":"response.failed","response":{"id":"resp_x","status":"failed","error":{"code":"server_error","message":"Generation failed"}}}` + "\n\n", "invalid_prompt"},
			{"paired ordinary", "invalid_prompt", `data: {"type":"response.failed","response":{"id":"resp_x","status":"failed","error":{"code":"invalid_function_parameters","message":"Generation failed"}}}` + "\n\n", ""},
		} {
			t.Run(fmt.Sprintf("stream=%t/%s", stream, tc.name), func(t *testing.T) {
				gin.SetMode(gin.TestMode)
				body := []byte(fmt.Sprintf(`{"model":"gpt-image-1","prompt":"draw a cat","response_format":"b64_json","stream":%t}`, stream))
				req := httptest.NewRequest(http.MethodPost, "/v1/images/generations", bytes.NewReader(body))
				req.Header.Set("Content-Type", "application/json")
				rec := httptest.NewRecorder()
				c, _ := gin.CreateTestContext(rec)
				c.Request = req
				raw := fmt.Sprintf(`{"type":"error","code":%q,"message":"Please try again..."}`, tc.code)
				upstreamBody := "data: " + raw + "\n\n" + tc.tail
				svc := &OpenAIGatewayService{cfg: &config.Config{}, httpUpstream: &httpUpstreamRecorder{resp: &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(upstreamBody))}}}
				parsed, err := svc.ParseOpenAIImagesRequest(c, body)
				require.NoError(t, err)
				account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth, Credentials: map[string]any{"access_token": "token-123"}}
				_, err = svc.ForwardImages(context.Background(), c, account, body, parsed, "")
				require.Error(t, err)
				require.Equal(t, tc.wantCode, OpenAIPolicyRejection(c))
				if stream && tc.tail == "" {
					require.Equal(t, http.StatusOK, rec.Code)
					require.Contains(t, rec.Body.String(), `"type":"upstream_error"`)
					require.Contains(t, rec.Body.String(), `"message":"stream disconnected before image generation completed"`)
					if tc.wantCode != "" {
						require.Contains(t, rec.Body.String(), `"code":"`+tc.wantCode+`"`)
					} else {
						require.NotContains(t, rec.Body.String(), `"code":`)
					}
					return
				}
				var failure *UpstreamFailoverError
				require.ErrorAs(t, err, &failure)
				require.Equal(t, http.StatusBadGateway, failure.StatusCode)
				require.False(t, c.Writer.Written())
				require.Equal(t, tc.wantCode, failure.OpenAIPolicyCode)
				require.Equal(t, tc.wantCode == "", failure.ShouldRetryNextAccount())
				require.Equal(t, tc.wantCode == "", failure.ShouldReportAccountScheduleFailure())
				if tc.tail == "" {
					require.Equal(t, upstreamBody, string(failure.ResponseBody))
					require.Equal(t, tc.wantCode == "", failure.RetryableOnSameAccount)
				}
			})
		}
	}
}

func TestOpenAIPolicyRejectionAPIKeyImagesRawKeepsOriginalResponseAndNeutralRating(t *testing.T) {
	for _, transport := range []string{"json", "sse", "multiline_sse", "json_mislabeled_sse"} {
		for _, outer := range []string{"invalid_prompt", ""} {
			t.Run(transport+"/"+outer, func(t *testing.T) {
				gin.SetMode(gin.TestMode)
				stream := transport != "json"
				body := []byte(fmt.Sprintf(`{"model":"gpt-image-2","prompt":"draw a cat","response_format":"b64_json","stream":%t}`, stream))
				req := httptest.NewRequest(http.MethodPost, "/v1/images/generations", bytes.NewReader(body))
				req.Header.Set("Content-Type", "application/json")
				rec := httptest.NewRecorder()
				c, _ := gin.CreateTestContext(rec)
				c.Request = req
				raw := fmt.Sprintf(`{"code":%q,"error":{"type":"server_error","code":"server_error","message":"Blocked"}}`, outer)
				contentType, responseBody := "application/json", raw
				if stream {
					contentType = "text/event-stream"
				}
				if transport == "sse" {
					responseBody = "event: error\ndata: " + raw + "\n\n"
				} else if transport == "multiline_sse" {
					responseBody = "event: error\ndata: " + strings.Replace(raw, `,"error":`, ",\ndata: \"error\":", 1) + "\n\n"
				}
				svc := &OpenAIGatewayService{cfg: &config.Config{}, httpUpstream: &httpUpstreamRecorder{resp: &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{contentType}}, Body: io.NopCloser(strings.NewReader(responseBody))}}}
				parsed, err := svc.ParseOpenAIImagesRequest(c, body)
				require.NoError(t, err)
				account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeAPIKey, Credentials: map[string]any{"api_key": "test-api-key"}}
				result, err := svc.ForwardImages(context.Background(), c, account, body, parsed, "")
				require.NoError(t, err)
				require.NotNil(t, result)
				require.Equal(t, http.StatusOK, rec.Code)
				require.Equal(t, outer, OpenAIPolicyRejection(c))
				if outer == "" {
					require.Equal(t, responseBody, rec.Body.String())
					return
				}
				expected := strings.Replace(responseBody, `"code":"server_error"`, `"code":"invalid_prompt"`, 1)
				require.Equal(t, expected, rec.Body.String())
			})
		}
	}
}

func TestOpenAIPolicyRejectionAPIKeyImagesRawRecoveryClearsPolicyMarker(t *testing.T) {
	c, rec := newOpenAIUpstreamErrorTestContext(t)
	svc := &OpenAIGatewayService{}
	account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeAPIKey}
	body := "data: " + `{"type":"error","error":{"code":"invalid_prompt","message":"Blocked"}}` + "\n\n" +
		"data: " + `{"type":"image_generation.completed","b64_json":"AA=="}` + "\n\n"
	resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
	_, count, _, _, err := svc.handleOpenAIImagesStreamingResponse(resp, c, time.Now(), nil, account)
	require.NoError(t, err)
	require.Equal(t, 1, count)
	require.Empty(t, OpenAIPolicyRejection(c))
	require.Equal(t, body, rec.Body.String())
}

func TestOpenAIPolicyRejectionAlphaSearchRawErrorCodeKeepsOriginal400(t *testing.T) {
	for _, outer := range []string{"invalid_prompt", ""} {
		t.Run(outer, func(t *testing.T) {
			raw := fmt.Sprintf(`{"code":%q,"error":{"type":"invalid_request_error","code":"server_error","message":"Please try again..."}}`, outer)
			svc, repo, account, c, rec, body := newAlphaSearchAPIKeyBadRequestFixture(t, raw)
			_, err := svc.ForwardAlphaSearch(context.Background(), c, account, body)
			var failure *UpstreamFailoverError
			require.ErrorAs(t, err, &failure)
			require.Equal(t, OpenAIAlphaSearchRejectedReason, failure.Reason)
			StopOpenAIPolicyFailover(c, account, failure)
			require.Equal(t, outer == "", failure.ShouldRetryNextAccount())
			require.Zero(t, repo.setErrorCalls)
			svc.WriteAlphaSearchResponse(c, failure.StatusCode, failure.ResponseHeaders, failure.ResponseBody)
			require.Equal(t, http.StatusBadRequest, rec.Code)
			expected := raw
			if outer != "" {
				expected = strings.Replace(raw, `"code":"server_error"`, `"code":"invalid_prompt"`, 1)
			}
			require.Equal(t, expected, rec.Body.String())
		})
	}
}

func TestOpenAIPolicyRejectionRawProtocolWrapperPreservesNestedCodeOnly(t *testing.T) {
	for _, transport := range []string{"responses_passthrough", "responses", "raw_cc", "raw_cc_stream", "raw_cc_multiline"} {
		for _, tt := range []struct{ name, platform, outer, inner, want string }{
			{"policy", PlatformOpenAI, "invalid_prompt", "server_error", "invalid_prompt"},
			{"ordinary", PlatformOpenAI, "", "server_error", "server_error"},
			{"specific code", PlatformOpenAI, "invalid_prompt", "invalid_function_parameters", "invalid_function_parameters"},
			{"other provider", PlatformGrok, "invalid_prompt", "server_error", "server_error"},
		} {
			// Grok requires model-specific usage and has a separate forwarding
			// contract. Verify its raw-frame handling independently of that route.
			if tt.platform != PlatformOpenAI && !strings.HasPrefix(transport, "raw_cc") {
				continue
			}
			t.Run(transport+"/"+tt.name, func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
				account := &Account{ID: 1, Platform: tt.platform, Type: AccountTypeAPIKey}
				raw := fmt.Sprintf(`{"code":%q,"error":{"type":"server_error","code":%q,"message":"Please try again..."},"usage":{"input_tokens":1,"output_tokens":0,"prompt_tokens":1,"completion_tokens":0}}`, tt.outer, tt.inner)
				contentType, body := "application/json", raw
				if transport == "raw_cc_stream" || transport == "raw_cc_multiline" {
					contentType = "text/event-stream"
					if transport == "raw_cc_multiline" {
						raw = strings.Replace(raw, `,"error":`, ",\ndata: \"error\":", 1)
					}
					body = "event: error\ndata: " + raw + "\n\ndata: [DONE]\n\n"
				}
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{contentType}}, Body: io.NopCloser(strings.NewReader(body))}
				switch transport {
				case "responses_passthrough":
					_, _ = svc.handleNonStreamingResponsePassthrough(context.Background(), resp, c, account, "gpt-5", "gpt-5")
				case "responses":
					_, _ = svc.handleNonStreamingResponse(context.Background(), resp, c, account, "gpt-5", "gpt-5")
				case "raw_cc":
					_, _ = svc.bufferRawChatCompletions(c, resp, account, "gpt-5", "gpt-5", "gpt-5", nil, nil, time.Now())
				case "raw_cc_stream", "raw_cc_multiline":
					_, _ = svc.streamRawChatCompletions(c, resp, account, "gpt-5", "gpt-5", "gpt-5", nil, nil, time.Now(), 0)
				}
				require.Equal(t, http.StatusOK, rec.Code)
				wantBody := strings.Replace(body, `"code":"`+tt.inner+`"`, `"code":"`+tt.want+`"`, 1)
				require.Equal(t, wantBody, rec.Body.String())
				if tt.platform == PlatformOpenAI {
					require.Equal(t, tt.outer, OpenAIPolicyRejection(c))
				} else {
					require.Empty(t, OpenAIPolicyRejection(c))
				}
			})
		}
	}
}

func TestOpenAIPolicyRejectionImagesFlatErrorBeforeReadFailureKeeps502(t *testing.T) {
	for _, code := range []string{"invalid_prompt", "server_error"} {
		t.Run(code, func(t *testing.T) {
			c, rec := newOpenAIUpstreamErrorTestContext(t)
			account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
			svc := &OpenAIGatewayService{}
			raw := fmt.Sprintf("data: {\"type\":\"error\",\"code\":%q,\"message\":\"Failed\"}\n\n", code)
			body := io.NopCloser(io.MultiReader(strings.NewReader(raw), &openAIImagesReadErrorBody{err: io.ErrUnexpectedEOF}))
			resp := &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: body}
			before := OpenAIImagesJSONKeepaliveAdjustedWrittenSize(c)
			_, _, _, _, readErr := svc.handleOpenAIImagesOAuthStreamingResponse(resp, c, time.Now(), "b64_json", "image_generation", "gpt-image-1", account)
			require.Error(t, readErr)
			err := svc.handleOpenAIImagesOAuthResponseError(context.Background(), c, account, "gpt-image-1", "https://example.test", resp, before, readErr)
			var failure *UpstreamFailoverError
			require.ErrorAs(t, err, &failure)
			require.Equal(t, http.StatusBadGateway, failure.StatusCode)
			require.Empty(t, rec.Body.String())
			wantPolicy := ""
			if code == "invalid_prompt" {
				wantPolicy = code
			}
			require.Equal(t, wantPolicy, OpenAIPolicyRejection(c))
			require.Equal(t, wantPolicy, failure.OpenAIPolicyCode)
			require.Equal(t, wantPolicy == "", failure.ShouldRetryNextAccount())
			require.Equal(t, wantPolicy == "", failure.ShouldReportAccountScheduleFailure())
		})
	}
}

func TestOpenAIPolicyRejectionAlphaSearchRawHTTP200KeepsOriginalOutcome(t *testing.T) {
	raw := `{"code":"invalid_prompt","error":{"type":"server_error","code":"server_error","message":"Blocked"}}`
	svc, repo, account, c, rec, body := newAlphaSearchAPIKeyBadRequestFixture(t, raw)
	svc.httpUpstream.(*httpUpstreamRecorder).resp.StatusCode = http.StatusOK
	result, err := svc.ForwardAlphaSearch(context.Background(), c, account, body)
	require.NoError(t, err)
	require.NotNil(t, result)
	require.Equal(t, http.StatusOK, rec.Code)
	require.Equal(t, 1, result.WebSearchCalls)
	require.Equal(t, "invalid_prompt", OpenAIPolicyRejection(c))
	require.Equal(t, strings.Replace(raw, `"code":"server_error"`, `"code":"invalid_prompt"`, 1), rec.Body.String())
	require.Zero(t, repo.setErrorCalls)
}

func TestOpenAIPolicyRejectionRawFrameKeepsSpecificErrorCodes(t *testing.T) {
	c, _ := newOpenAIUpstreamErrorTestContext(t)
	account := &Account{Platform: PlatformOpenAI}
	payload := []byte(`{"type":"error","code":"invalid_prompt","error":{"code":"server_error","message":"Blocked"}}`)
	observeOpenAIPolicyEvent(c, account, payload, "error")
	client, changed := policyClientFrameCode(c, account, payload, "error")
	require.True(t, changed)
	require.JSONEq(t, `{"type":"error","code":"invalid_prompt","error":{"code":"invalid_prompt","message":"Blocked"}}`, string(client))
	ordinary, changed := policyClientFrameCode(c, account, []byte(`{"type":"error","error":{"code":"server_error","message":"Ordinary"}}`), "error")
	require.False(t, changed)
	require.Equal(t, "server_error", gjson.GetBytes(ordinary, "error.code").String())
	other, changed := policyClientFrameCode(c, &Account{Platform: PlatformGrok}, payload, "error")
	require.False(t, changed)
	require.Equal(t, payload, other)
	both := []byte(`{"error":{"code":"server_error"},"response":{"error":{"code":"invalid_prompt"}}}`)
	patched, changed := patchOpenAIClientPolicyPayload(both, openAIPolicyRejectionCode(account, both))
	require.True(t, changed)
	require.JSONEq(t, `{"error":{"code":"invalid_prompt"},"response":{"error":{"code":"invalid_prompt"}}}`, string(patched))
}

func TestOpenAIPolicyRejectionMultilineNativeSSERetainsOriginal502(t *testing.T) {
	for _, transport := range []string{"native", "native_async", "passthrough"} {
		for _, code := range []string{"invalid_prompt", "server_error"} {
			t.Run(transport+"/"+code, func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				cfg := &config.Config{}
				if transport == "native_async" {
					cfg.Gateway.StreamDataIntervalTimeout = 30
				}
				svc := &OpenAIGatewayService{cfg: cfg, toolCorrector: NewCodexToolCorrector()}
				account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
				body := "event: response.failed\ndata: " + `{"type":"response.failed","response":{"status":"failed",` + "\ndata: " + fmt.Sprintf(`"error":{"code":%q,"type":"invalid_request_error","message":"Please try again..."}}}`, code) + "\n\n"
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
				var err error
				if transport == "passthrough" {
					_, err = svc.handleStreamingResponsePassthrough(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
				} else {
					_, err = svc.handleStreamingResponse(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
				}
				var failure *UpstreamFailoverError
				require.ErrorAs(t, err, &failure)
				require.Equal(t, http.StatusBadGateway, failure.StatusCode)
				require.False(t, c.Writer.Written())
				require.Empty(t, rec.Body.String())
				require.JSONEq(t, `{"error":{"type":"upstream_error","message":"Upstream response failed"}}`, string(failure.ResponseBody))
				wantPolicy := ""
				if code == "invalid_prompt" {
					wantPolicy = code
				}
				require.Equal(t, wantPolicy, OpenAIPolicyRejection(c))
				require.Equal(t, wantPolicy, failure.OpenAIPolicyCode)
				require.Equal(t, wantPolicy == "", failure.ShouldRetryNextAccount())
				require.Equal(t, wantPolicy == "", failure.ShouldReportAccountScheduleFailure())
			})
		}
	}
}

func TestOpenAIPolicyRejectionImagesExplicitOuterOrdinaryTerminalSupersedesFlatPolicy(t *testing.T) {
	c, rec := newOpenAIUpstreamErrorTestContext(t)
	svc := &OpenAIGatewayService{cfg: &config.Config{}}
	account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	body := `data: {"type":"error","code":"invalid_prompt","message":"Blocked"}` + "\n\n" +
		`data: {"type":"response.failed","code":"rate_limit_exceeded","response":{"id":"resp_x","status":"failed","error":{"code":"server_error","type":"rate_limit_error","message":"Rate limit reached"}}}` + "\n\n"
	resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
	_, _, _, err := svc.handleOpenAIImagesOAuthNonStreamingResponse(resp, c, "b64_json", "gpt-image-1", account)
	var upstreamErr *OpenAIImagesUpstreamError
	require.ErrorAs(t, err, &upstreamErr)
	require.Equal(t, http.StatusTooManyRequests, rec.Code)
	require.Empty(t, OpenAIPolicyRejection(c))
	require.JSONEq(t, `{"error":{"code":"server_error","type":"rate_limit_error","message":"Rate limit reached"}}`, rec.Body.String())
}

// A reader with controlled chunk boundaries makes the pre-read flush visible
// without a sleep or a race against the next upstream chunk.
type policyRawReadSteps struct {
	steps           []string
	beforeThirdRead func()
	index           int
}

func (r *policyRawReadSteps) Read(p []byte) (int, error) {
	if r.index == 2 && r.beforeThirdRead != nil {
		r.beforeThirdRead()
	}
	if r.index >= len(r.steps) {
		return 0, io.EOF
	}
	n := copy(p, r.steps[r.index])
	if n != len(r.steps[r.index]) {
		panic("short test read buffer")
	}
	r.index++
	return n, nil
}

func TestOpenAIPolicyRejectionRawOrdinaryChunkFlushesAfterInvalidData(t *testing.T) {
	for _, prefix := range []string{"{malformed", `{"broken":1,`} {
		for _, platform := range []string{PlatformOpenAI, PlatformGrok} {
			t.Run(platform+"/"+prefix, func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				svc := &OpenAIGatewayService{cfg: &config.Config{}}
				account := &Account{ID: 1, Platform: platform, Type: AccountTypeAPIKey}
				chunk := `data: {"choices":[{"index":0,"delta":{"content":"visible ordinary output"}}]}` + "\n"
				steps := []string{"data: " + prefix + "\n", chunk, "data: [DONE]\n\n"}
				receivedBeforeRead := false
				reader := &policyRawReadSteps{steps: steps, beforeThirdRead: func() {
					receivedBeforeRead = rec.Flushed && strings.Contains(rec.Body.String(), chunk)
				}}
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(reader)}
				_, err := svc.streamRawChatCompletions(c, resp, account, "gpt-5", "gpt-5", "gpt-5", nil, nil, time.Now(), 0)
				require.NoError(t, err)
				require.Equal(t, http.StatusOK, rec.Code)
				require.Empty(t, OpenAIPolicyRejection(c))
				require.Equal(t, strings.Join(steps, ""), rec.Body.String())
				require.True(t, receivedBeforeRead, "complete ordinary output must be flushed before the next upstream read")
			})
		}
	}
}

func TestOpenAIPolicyRejectionMultilineOrdinaryFailureKeepsOriginal502OnIdle(t *testing.T) {
	c, rec := newOpenAIUpstreamErrorTestContext(t)
	svc := &OpenAIGatewayService{
		cfg:           &config.Config{Gateway: config.GatewayConfig{StreamDataIntervalTimeout: 1}},
		toolCorrector: NewCodexToolCorrector(),
	}
	account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	reader, writer := io.Pipe()
	defer reader.Close()
	defer writer.Close()
	// The provider stalls inside syntactically incomplete JSON. Once the
	// existing idle deadline expires, the old failed-frame verdict must win
	// over the generic stream-timeout failover path.
	go func() {
		_, _ = io.WriteString(writer, "event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"status\":\"failed\",\n")
	}()
	resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: reader}
	_, err := svc.handleStreamingResponse(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
	var failure *UpstreamFailoverError
	require.ErrorAs(t, err, &failure)
	require.Equal(t, http.StatusBadGateway, failure.StatusCode)
	require.JSONEq(t, `{"error":{"type":"upstream_error","message":"Upstream response failed"}}`, string(failure.ResponseBody))
	require.False(t, failure.SafeToFailoverAfterWrite)
	require.Empty(t, failure.OpenAIPolicyCode)
	require.Empty(t, OpenAIPolicyRejection(c))
	require.True(t, failure.ShouldRetryNextAccount())
	require.True(t, failure.ShouldReportAccountScheduleFailure())
	require.False(t, c.Writer.Written())
	require.Empty(t, rec.Body.String())
}

func TestOpenAIPolicyRejectionMultilinePairedFailureRetainsClientCodeAfterOutput(t *testing.T) {
	for _, transport := range []string{"native", "native_async", "passthrough"} {
		for _, tt := range []struct{ bareCode, terminalCode, wantCode, wantPolicy string }{
			{"bio_policy", "server_error", "bio_policy", "bio_policy"},
			{"bio_policy", "invalid_function_parameters", "invalid_function_parameters", ""},
			{"server_error", "server_error", "server_error", ""},
		} {
			t.Run(transport+"/"+tt.bareCode+"/"+tt.terminalCode, func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				cfg := &config.Config{}
				if transport == "native_async" {
					cfg.Gateway.StreamDataIntervalTimeout = 30
				}
				svc := &OpenAIGatewayService{cfg: cfg, toolCorrector: NewCodexToolCorrector()}
				account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
				body := `data: {"type":"response.output_text.delta","delta":"partial"}` + "\n\n" +
					fmt.Sprintf(`data: {"type":"error","error":{"code":%q,"message":"Blocked"}}`, tt.bareCode) + "\n\n" +
					"event: response.failed\ndata: " + `{"type":"response.failed","response":{"created_at":123,"status":"failed",` + "\ndata: " +
					fmt.Sprintf(`"error":{"code":%q,"message":"Generation failed"}}}`, tt.terminalCode) + "\n\n"
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
				var err error
				if transport == "passthrough" {
					_, err = svc.handleStreamingResponsePassthrough(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
				} else {
					_, err = svc.handleStreamingResponse(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
				}
				require.Error(t, err)
				require.Equal(t, http.StatusOK, rec.Code)
				require.Equal(t, tt.wantPolicy, OpenAIPolicyRejection(c))
				clientTerminal := ""
				forEachOpenAISSEFrame(rec.Body.String(), func(eventType string, payload []byte) {
					if eventType == "response.failed" && gjson.ValidBytes(payload) {
						clientTerminal = string(payload)
					}
				})
				require.NotEmpty(t, clientTerminal, rec.Body.String())
				require.JSONEq(t, fmt.Sprintf(`{"type":"response.failed","response":{"created_at":123,"status":"failed","error":{"code":%q,"message":"Generation failed"}}}`, tt.wantCode), clientTerminal)
				require.Contains(t, rec.Body.String(), `"delta":"partial"`)
			})
		}
	}
}

func TestOpenAIPolicyRejectionMultilinePairedFailureWithoutCreatedAt(t *testing.T) {
	c, rec := newOpenAIUpstreamErrorTestContext(t)
	svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
	account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	body := `data: {"type":"response.output_text.delta","delta":"partial"}` + "\n\n" +
		`data: {"type":"error","error":{"code":"bio_policy","message":"Blocked"}}` + "\n\n" +
		"event: response.failed\ndata: " + `{"type":"response.failed","response":{"status":"failed",` + "\ndata: " +
		`"error":{"code":"server_error","message":"Generation failed"}}}` + "\n\n"
	resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
	_, err := svc.handleStreamingResponse(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
	require.Error(t, err)
	require.Equal(t, http.StatusOK, rec.Code)
	clientTerminal := ""
	forEachOpenAISSEFrame(rec.Body.String(), func(eventType string, payload []byte) {
		if eventType == "response.failed" && gjson.ValidBytes(payload) {
			clientTerminal = string(payload)
		}
	})
	require.NotEmpty(t, clientTerminal, rec.Body.String())
	require.Greater(t, gjson.Get(clientTerminal, "response.created_at").Int(), int64(0))
	require.Equal(t, "bio_policy", gjson.Get(clientTerminal, "response.error.code").String())
	require.Equal(t, "Generation failed", gjson.Get(clientTerminal, "response.error.message").String())
}

func TestOpenAIPolicyRejectionWSBridgeMultilineFailureKeepsOriginal502(t *testing.T) {
	for _, code := range []string{"invalid_prompt", "server_error"} {
		t.Run(code, func(t *testing.T) {
			c, _ := newOpenAIUpstreamErrorTestContext(t)
			body := "event: response.failed\ndata: " + `{"type":"response.failed","response":{"status":"failed",` + "\ndata: " +
				fmt.Sprintf(`"error":{"code":%q,"type":"invalid_request_error","message":"Please try again..."}}}`, code) + "\n\n"
			svc := &OpenAIGatewayService{cfg: &config.Config{}, httpUpstream: &httpUpstreamRecorder{resp: &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body))}}}
			account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeAPIKey, Concurrency: 1}
			payload := []byte(`{"type":"response.create","model":"gpt-5","input":"hi"}`)
			var writes [][]byte
			_, err := svc.proxyOpenAIWSHTTPBridgeTurn(context.Background(), c, account, "sk-test", payload, len(payload), "gpt-5", "", "", "", "", 1, nil, func(message []byte) error {
				writes = append(writes, append([]byte(nil), message...))
				return nil
			})
			var failure *UpstreamFailoverError
			require.ErrorAs(t, err, &failure)
			require.Equal(t, http.StatusBadGateway, failure.StatusCode)
			require.JSONEq(t, `{"error":{"message":"upstream error event","type":"upstream_error"}}`, string(failure.ResponseBody))
			require.Empty(t, writes)
			wantPolicy := ""
			if code == "invalid_prompt" {
				wantPolicy = code
			}
			require.Equal(t, wantPolicy, OpenAIPolicyRejection(c))
			require.Equal(t, wantPolicy, failure.OpenAIPolicyCode)
			require.Equal(t, wantPolicy == "", failure.ShouldRetryNextAccount())
			require.Equal(t, wantPolicy == "", failure.ShouldReportAccountScheduleFailure())
		})
	}
}

func TestOpenAIPolicyRejectionWSBridgeMultilineFailedAfterOutputKeepsClientCode(t *testing.T) {
	c, _ := newOpenAIUpstreamErrorTestContext(t)
	body := `data: {"type":"response.output_text.delta","delta":"partial"}` + "\n\n" +
		`data: {"type":"error","error":{"code":"bio_policy","message":"Blocked"}}` + "\n\n" +
		"event: response.failed\ndata: " + `{"type":"response.failed","response":{"created_at":123,"status":"failed",` + "\ndata: " +
		`"error":{"code":"server_error","message":"Generation failed"}}}` + "\n\n"
	svc := &OpenAIGatewayService{cfg: &config.Config{}, httpUpstream: &httpUpstreamRecorder{resp: &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body))}}}
	account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeAPIKey, Concurrency: 1}
	payload := []byte(`{"type":"response.create","model":"gpt-5","input":"hi"}`)
	var writes [][]byte
	result, err := svc.proxyOpenAIWSHTTPBridgeTurn(context.Background(), c, account, "sk-test", payload, len(payload), "gpt-5", "", "", "", "", 1, nil, func(message []byte) error {
		writes = append(writes, append([]byte(nil), message...))
		return nil
	})
	require.NoError(t, err)
	require.NotNil(t, result)
	require.Equal(t, "response.failed", result.UpstreamTerminalEvent)
	require.Equal(t, "bio_policy", OpenAIPolicyRejection(c))
	require.Len(t, writes, 2)
	require.JSONEq(t, `{"type":"response.output_text.delta","delta":"partial"}`, string(writes[0]))
	require.JSONEq(t, `{"type":"response.failed","response":{"created_at":123,"status":"failed","error":{"code":"bio_policy","message":"Generation failed"}}}`, string(writes[1]))
}

func TestOpenAIPolicyRejectionMultilineIncompleteKeepsSelectedOutcome(t *testing.T) {
	for _, transport := range []string{"native", "native_async", "passthrough", "ws_http_bridge"} {
		for _, tt := range []struct{ reason, precedingCode, wantPolicy string }{
			{"content_filter", "", "content_filter"},
			{"max_output_tokens", "", ""},
			{"content_filter", "server_error", ""},
		} {
			t.Run(transport+"/"+tt.reason+"/"+tt.precedingCode, func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				cfg := &config.Config{}
				if transport == "native_async" {
					cfg.Gateway.StreamDataIntervalTimeout = 30
				}
				svc := &OpenAIGatewayService{cfg: cfg, toolCorrector: NewCodexToolCorrector()}
				account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth, Concurrency: 1}
				body := "event: response.incomplete\ndata: " + `{"type":"response.incomplete","response":{"id":"r","created_at":123,"status":"incomplete",` + "\ndata: " +
					fmt.Sprintf(`"incomplete_details":{"reason":%q},"output":[]}}`, tt.reason) + "\n\n"
				if tt.precedingCode != "" {
					body = `data: {"type":"response.output_text.delta","delta":"partial"}` + "\n\n" +
						fmt.Sprintf(`data: {"type":"error","error":{"code":%q,"message":"Generation failed"}}`, tt.precedingCode) + "\n\n" + body
				}
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
				var err error
				var wsMessages [][]byte
				switch transport {
				case "passthrough":
					_, err = svc.handleStreamingResponsePassthrough(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
				case "ws_http_bridge":
					svc.httpUpstream = &httpUpstreamRecorder{resp: resp}
					payload := []byte(`{"type":"response.create","model":"gpt-5","input":"hi"}`)
					_, err = svc.proxyOpenAIWSHTTPBridgeTurn(context.Background(), c, account, "sk-test", payload, len(payload), "gpt-5", "", "", "", "", 2, nil, func(message []byte) error {
						wsMessages = append(wsMessages, append([]byte(nil), message...))
						return nil
					})
				default:
					_, err = svc.handleStreamingResponse(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
				}
				if transport != "ws_http_bridge" {
					require.Equal(t, http.StatusOK, rec.Code)
				}
				require.Equal(t, tt.wantPolicy, OpenAIPolicyRejection(c))
				if tt.precedingCode != "" {
					require.Error(t, err)
					var wire string
					if transport == "ws_http_bridge" {
						for _, message := range wsMessages {
							wire += string(message) + "\n"
						}
					} else {
						wire = rec.Body.String()
					}
					require.Contains(t, wire, `"code":"server_error"`)
					require.Contains(t, wire, "Generation failed")
					require.NotContains(t, wire, "content_filter")
					return
				}
				require.NoError(t, err)
				if tt.wantPolicy != "" {
					var terminal string
					if transport == "ws_http_bridge" {
						for _, message := range wsMessages {
							if gjson.GetBytes(message, "type").String() == "response.incomplete" && gjson.ValidBytes(message) {
								terminal = string(message)
							}
						}
					} else {
						forEachOpenAISSEFrame(rec.Body.String(), func(eventType string, payload []byte) {
							if eventType == "response.incomplete" && gjson.ValidBytes(payload) {
								terminal = string(payload)
							}
						})
					}
					require.NotEmpty(t, terminal)
					require.Equal(t, "content_filter", gjson.Get(terminal, "response.incomplete_details.reason").String())
				} else if transport == "passthrough" {
					require.Equal(t, body, rec.Body.String())
				}
			})
		}
	}
}

func TestOpenAIPolicyRejectionImagesNamedFailureKeepsOriginalOutcome(t *testing.T) {
	for _, stream := range []bool{false, true} {
		for _, code := range []string{"invalid_prompt", "invalid_function_parameters"} {
			t.Run(fmt.Sprintf("stream=%t/%s", stream, code), func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				body := "event: response.failed\ndata: " + fmt.Sprintf(`{"response":{"id":"r","status":"failed","error":{"code":%q,"message":"Blocked"}}}`, code) + "\n\n"
				svc := &OpenAIGatewayService{cfg: &config.Config{}}
				account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
				wantPolicy := ""
				if code == "invalid_prompt" {
					wantPolicy = code
				}
				if stream {
					_, count, _, _, err := svc.handleOpenAIImagesOAuthStreamingResponse(resp, c, time.Now(), "b64_json", "image_generation", "gpt-image-1", account)
					require.Error(t, err)
					require.Zero(t, count)
					require.Equal(t, http.StatusOK, rec.Code)
					wantError := `{"type":"error","error":{"type":"upstream_error","message":"stream disconnected before image generation completed"}}`
					if wantPolicy != "" {
						wantError = `{"type":"error","error":{"type":"upstream_error","message":"stream disconnected before image generation completed","code":"invalid_prompt"}}`
					}
					forEachOpenAISSEFrame(rec.Body.String(), func(eventType string, payload []byte) {
						require.Equal(t, "error", eventType)
						require.JSONEq(t, wantError, string(payload))
					})
					require.Contains(t, rec.Body.String(), "stream disconnected before image generation completed")
				} else {
					_, _, _, err := svc.handleOpenAIImagesOAuthNonStreamingResponse(resp, c, "b64_json", "gpt-image-1", account)
					var failure *UpstreamFailoverError
					require.ErrorAs(t, err, &failure)
					require.Equal(t, http.StatusBadGateway, failure.StatusCode)
					require.Equal(t, body, string(failure.ResponseBody))
					require.Equal(t, wantPolicy, failure.OpenAIPolicyCode)
					require.Equal(t, wantPolicy == "", failure.ShouldRetryNextAccount())
					require.Equal(t, wantPolicy == "", failure.ShouldReportAccountScheduleFailure())
					require.False(t, c.Writer.Written())
				}
				require.Equal(t, wantPolicy, OpenAIPolicyRejection(c))
			})
		}
	}
}

func TestOpenAIPolicyRejectionImagesOrdinaryIncompleteSupersedesFlatError(t *testing.T) {
	for _, reason := range []string{"max_output_tokens", "content_filter"} {
		t.Run(reason, func(t *testing.T) {
			c, rec := newOpenAIUpstreamErrorTestContext(t)
			body := `data: {"type":"error","code":"invalid_prompt","message":"Blocked"}` + "\n\n" +
				fmt.Sprintf(`data: {"type":"response.incomplete","response":{"id":"r","status":"incomplete","incomplete_details":{"reason":%q},"output":[]}}`, reason) + "\n\n"
			svc := &OpenAIGatewayService{cfg: &config.Config{}}
			account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
			resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
			_, count, _, _, err := svc.handleOpenAIImagesOAuthStreamingResponse(resp, c, time.Now(), "b64_json", "image_generation", "gpt-image-1", account)
			require.Error(t, err)
			require.Zero(t, count)
			require.Equal(t, http.StatusOK, rec.Code)
			wantPolicy := ""
			wantError := `{"type":"error","error":{"type":"upstream_error","message":"stream disconnected before image generation completed"}}`
			if reason == "content_filter" {
				wantPolicy = reason
				wantError = `{"type":"error","error":{"type":"upstream_error","message":"stream disconnected before image generation completed","code":"content_filter"}}`
			}
			require.Equal(t, wantPolicy, OpenAIPolicyRejection(c))
			require.Equal(t, "event: error\ndata: "+wantError+"\n\n", rec.Body.String())
		})
	}
}

func TestOpenAIPolicyRejectionNativeNamedFlatErrorTimeoutNeutral(t *testing.T) {
	for _, code := range []string{"invalid_prompt", "invalid_function_parameters"} {
		t.Run(code, func(t *testing.T) {
			c, rec := newOpenAIUpstreamErrorTestContext(t)
			repo := &errorPolicyRepoStub{}
			settings := NewSettingService(&settingRepoStub{values: map[string]string{
				SettingKeyStreamTimeoutSettings: `{"enabled":true,"action":"temp_unsched","temp_unsched_minutes":1,"threshold_count":1,"threshold_window_minutes":1}`,
			}}, nil)
			svc := &OpenAIGatewayService{cfg: &config.Config{Gateway: config.GatewayConfig{StreamDataIntervalTimeout: 1}}, toolCorrector: NewCodexToolCorrector(), rateLimitService: &RateLimitService{accountRepo: repo, settingService: settings}}
			account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
			reader, writer := io.Pipe()
			defer reader.Close()
			defer writer.Close()
			go func() {
				_, _ = io.WriteString(writer, "event: error\ndata: "+fmt.Sprintf(`{"type":"invalid_request_error","code":%q,"message":"Please try again..."}`, code)+"\n\n")
			}()
			resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: reader}
			_, err := svc.handleStreamingResponse(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
			var failure *UpstreamFailoverError
			require.ErrorAs(t, err, &failure)
			require.Equal(t, http.StatusBadGateway, failure.StatusCode)
			require.JSONEq(t, `{"error":{"message":"OpenAI upstream stream idle timeout before model output","type":"upstream_error"}}`, string(failure.ResponseBody))
			require.True(t, failure.SafeToFailoverAfterWrite)
			require.Empty(t, rec.Body.String())
			if code == "invalid_prompt" {
				require.Equal(t, code, OpenAIPolicyRejection(c))
				require.Equal(t, code, failure.OpenAIPolicyCode)
				require.Zero(t, repo.tempCalls)
				require.False(t, failure.ShouldRetryNextAccount())
				require.False(t, failure.ShouldReportAccountScheduleFailure())
			} else {
				require.Empty(t, OpenAIPolicyRejection(c))
				require.Equal(t, 1, repo.tempCalls)
				require.True(t, failure.ShouldRetryNextAccount())
				require.True(t, failure.ShouldReportAccountScheduleFailure())
			}
		})
	}
}

func TestOpenAIPolicyRejectionFirstOutputTimeoutKeepsOriginal504AndNeutralRating(t *testing.T) {
	for _, code := range []string{"invalid_prompt", ""} {
		t.Run(code, func(t *testing.T) {
			c, _ := newOpenAIUpstreamErrorTestContext(t)
			repo := &errorPolicyRepoStub{}
			settings := NewSettingService(&settingRepoStub{values: map[string]string{
				SettingKeyStreamTimeoutSettings: `{"enabled":true,"action":"temp_unsched","temp_unsched_minutes":1,"threshold_count":1,"threshold_window_minutes":1}`,
			}}, nil)
			svc := &OpenAIGatewayService{rateLimitService: &RateLimitService{accountRepo: repo, settingService: settings}}
			account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
			if code != "" {
				markOpenAIPolicyRejection(c, account, []byte(fmt.Sprintf(`{"error":{"code":%q}}`, code)))
			}
			failure := svc.newOpenAIFirstOutputTimeoutError(context.Background(), c, account, nil, "", time.Now(), "gpt-5", "", time.Second, "semantic_output", nil)
			require.Equal(t, http.StatusGatewayTimeout, failure.StatusCode)
			require.JSONEq(t, `{"error":{"type":"first_output_timeout","message":"Upstream produced no output before the deadline"}}`, string(failure.ResponseBody))
			require.True(t, failure.SafeToFailoverAfterWrite)
			require.Equal(t, code, failure.OpenAIPolicyCode)
			if code == "" {
				require.Equal(t, 1, repo.tempCalls)
				require.True(t, failure.ShouldRetryNextAccount())
				require.True(t, failure.ShouldReportAccountScheduleFailure())
			} else {
				require.Zero(t, repo.tempCalls)
				require.False(t, failure.ShouldRetryNextAccount())
				require.False(t, failure.ShouldReportAccountScheduleFailure())
			}
		})
	}
}

func TestOpenAIPolicyRejectionNativeNamedFlatErrorTimeoutAfterOutput(t *testing.T) {
	for _, code := range []string{"invalid_prompt", "invalid_function_parameters"} {
		t.Run(code, func(t *testing.T) {
			c, rec := newOpenAIUpstreamErrorTestContext(t)
			repo := &errorPolicyRepoStub{}
			settings := NewSettingService(&settingRepoStub{values: map[string]string{
				SettingKeyStreamTimeoutSettings: `{"enabled":true,"action":"temp_unsched","temp_unsched_minutes":1,"threshold_count":1,"threshold_window_minutes":1}`,
			}}, nil)
			svc := &OpenAIGatewayService{cfg: &config.Config{Gateway: config.GatewayConfig{StreamDataIntervalTimeout: 1}}, toolCorrector: NewCodexToolCorrector(), rateLimitService: &RateLimitService{accountRepo: repo, settingService: settings}}
			account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
			reader, writer := io.Pipe()
			defer reader.Close()
			defer writer.Close()
			go func() {
				_, _ = io.WriteString(writer, `data: {"type":"response.output_text.delta","delta":"partial"}`+"\n\nevent: error\ndata: "+fmt.Sprintf(`{"type":"invalid_request_error","code":%q,"message":"Please try again..."}`, code)+"\n\n")
			}()
			resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: reader}
			_, err := svc.handleStreamingResponse(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
			require.EqualError(t, err, "stream data interval timeout")
			require.Equal(t, http.StatusOK, rec.Code)
			require.Contains(t, rec.Body.String(), `"delta":"partial"`)
			wantCode := "stream_timeout"
			if code == "invalid_prompt" {
				wantCode = code
				require.Equal(t, code, OpenAIPolicyRejection(c))
				require.Zero(t, repo.tempCalls)
			} else {
				require.Empty(t, OpenAIPolicyRejection(c))
				require.Equal(t, 1, repo.tempCalls)
			}
			require.Contains(t, rec.Body.String(), `"code":"`+wantCode+`","message":"Upstream response stream timed out"`)
		})
	}
}

func TestOpenAIPolicyRejectionImagesNamedErrorTimeoutKeepsOriginalOutcome(t *testing.T) {
	for _, transport := range []string{"oauth_responses", "oauth_direct", "api_key"} {
		for _, code := range []string{"invalid_prompt", "invalid_function_parameters"} {
			t.Run(transport+"/"+code, func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				body := "event: response.failed\ndata: " + fmt.Sprintf(`{"response":{"id":"r","status":"failed","error":{"code":%q,"message":"Blocked"}}}`, code) + "\n\n"
				svc := &OpenAIGatewayService{cfg: &config.Config{Gateway: config.GatewayConfig{ImageStreamDataIntervalTimeout: 1}}}
				account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
				reader, writer := io.Pipe()
				defer reader.Close()
				defer writer.Close()
				go func() { _, _ = io.WriteString(writer, body) }()
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: reader}
				var count int
				var err error
				switch transport {
				case "oauth_responses":
					_, count, _, _, err = svc.handleOpenAIImagesOAuthStreamingResponse(resp, c, time.Now(), "b64_json", "image_generation", "gpt-image-1", account)
				case "oauth_direct":
					direct := &OpenAIImagesRequest{Model: "gpt-image-1", ResponseFormat: "b64_json"}
					_, count, _, _, err = svc.handleOpenAIImagesStreamingResponse(resp, c, time.Now(), direct, account)
				case "api_key":
					account.Type = AccountTypeAPIKey
					_, count, _, _, err = svc.handleOpenAIImagesStreamingResponse(resp, c, time.Now(), nil, account)
				}
				require.EqualError(t, err, "image stream data interval timeout")
				require.Equal(t, http.StatusOK, rec.Code)
				require.Zero(t, count)
				wantPolicy := ""
				wantError := `{"type":"error","error":{"type":"upstream_error","message":"upstream image stream idle for 1s"}}`
				if code == "invalid_prompt" {
					wantPolicy = code
					wantError = `{"type":"error","error":{"type":"upstream_error","message":"upstream image stream idle for 1s","code":"invalid_prompt"}}`
				}
				require.Equal(t, wantPolicy, OpenAIPolicyRejection(c))
				terminal := ""
				forEachOpenAISSEFrame(rec.Body.String(), func(eventType string, payload []byte) {
					if eventType == "error" && gjson.GetBytes(payload, "error.message").String() == "upstream image stream idle for 1s" {
						terminal = string(payload)
					}
				})
				require.NotEmpty(t, terminal, rec.Body.String())
				require.JSONEq(t, wantError, terminal)
			})
		}
	}
}

func TestOpenAIPolicyRejectionSelectedCancellationSupersedesNamedError(t *testing.T) {
	for _, transport := range []string{"native", "passthrough", "compat"} {
		for _, terminalType := range []string{"response.cancelled", "response.canceled", "response.done"} {
			for _, terminalCode := range []string{"request_cancelled", "bio_policy"} {
				t.Run(transport+"/"+terminalType+"/"+terminalCode, func(t *testing.T) {
					c, rec := newOpenAIUpstreamErrorTestContext(t)
					body := "event: error\ndata: " + `{"type":"invalid_request_error","code":"invalid_prompt","message":"Blocked"}` + "\n\n" +
						fmt.Sprintf(`data: {"type":%q,"response":{"id":"r","object":"response","created_at":123,"status":"cancelled","output":[],"usage":{"input_tokens":3,"output_tokens":2},"error":{"code":%q,"message":"Cancelled"}}}`, terminalType, terminalCode) + "\n\n"
					svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
					account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
					resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
					switch transport {
					case "native":
						result, err := svc.handleSSEToJSON(resp, c, account, []byte(body), "gpt-5", "gpt-5")
						require.NoError(t, err)
						require.Equal(t, 3, result.OpenAIUsage.InputTokens)
						require.Equal(t, 2, result.OpenAIUsage.OutputTokens)
					case "passthrough":
						result, err := svc.handlePassthroughSSEToJSON(resp, c, account, []byte(body), "gpt-5", "gpt-5")
						require.NoError(t, err)
						require.Equal(t, 3, result.OpenAIUsage.InputTokens)
						require.Equal(t, 2, result.OpenAIUsage.OutputTokens)
					case "compat":
						result, usage, _, _, err := svc.readOpenAICompatBufferedTerminal(resp, c, account, "test", "")
						require.NoError(t, err)
						require.Equal(t, "cancelled", result.Status)
						require.Equal(t, 3, usage.InputTokens)
						require.Equal(t, 2, usage.OutputTokens)
					}
					if transport != "compat" {
						require.Equal(t, http.StatusOK, rec.Code)
						require.JSONEq(t, fmt.Sprintf(`{"id":"r","object":"response","created_at":123,"status":"cancelled","output":[],"usage":{"input_tokens":3,"output_tokens":2},"error":{"code":%q,"message":"Cancelled"}}`, terminalCode), rec.Body.String())
					}
					wantPolicy := ""
					if terminalCode == "bio_policy" {
						wantPolicy = terminalCode
					}
					require.Equal(t, wantPolicy, OpenAIPolicyRejection(c))
				})
			}
		}
	}
}

func TestOpenAIPolicyRejectionBufferedSSENamedWrapperAddsOnlyMachineCode(t *testing.T) {
	for _, passthrough := range []bool{false, true} {
		for _, newline := range []string{"\n", "\r\n"} {
			for _, tt := range []struct{ platform, outer, inner, wantCode, wantPolicy string }{
				{PlatformOpenAI, "invalid_prompt", "server_error", "invalid_prompt", "invalid_prompt"},
				{PlatformOpenAI, "", "server_error", "server_error", ""},
				{PlatformOpenAI, "invalid_prompt", "invalid_function_parameters", "invalid_function_parameters", "invalid_prompt"},
				{PlatformGrok, "invalid_prompt", "server_error", "server_error", ""},
			} {
				t.Run(fmt.Sprintf("passthrough=%t/line=%q/%s/%s/%s", passthrough, newline, tt.platform, tt.outer, tt.inner), func(t *testing.T) {
					c, rec := newOpenAIUpstreamErrorTestContext(t)
					ordinary := "event: response.metadata" + newline + `data: {"type":"response.metadata","code":"server_error"}` + newline + newline
					errorFrame := "event: error" + newline + fmt.Sprintf(`data: {"type":"invalid_request_error","code":%q,`, tt.outer) + newline +
						fmt.Sprintf(`data: "error":{"type":"server_error","code":%q,"message":"Please try again..."}}`, tt.inner) + newline + newline
					body := ordinary + errorFrame
					svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
					account := &Account{ID: 1, Platform: tt.platform, Type: AccountTypeOAuth}
					resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
					var err error
					if passthrough {
						_, err = svc.handlePassthroughSSEToJSON(resp, c, account, []byte(body), "gpt-5", "gpt-5")
					} else {
						_, err = svc.handleSSEToJSON(resp, c, account, []byte(body), "gpt-5", "gpt-5")
					}
					require.NoError(t, err)
					require.Equal(t, http.StatusOK, rec.Code)
					require.Equal(t, tt.wantPolicy, OpenAIPolicyRejection(c))
					want := ordinary + strings.Replace(errorFrame, `"code":"`+tt.inner+`"`, `"code":"`+tt.wantCode+`"`, 1)
					require.Equal(t, want, rec.Body.String())
				})
			}
		}
	}
}

func TestOpenAIPolicyRejectionIncompleteOrdinaryFailureHasBoundedLookahead(t *testing.T) {
	for _, transport := range []string{"ws_http_bridge", "passthrough", "native_sync", "native_keepalive"} {
		t.Run(transport, func(t *testing.T) {
			c, rec := newOpenAIUpstreamErrorTestContext(t)
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
			defer cancel()
			reader, writer := io.Pipe()
			defer reader.Close()
			defer writer.Close()
			// Close the pipe on the outer test deadline too, so a regression
			// cannot leave a synchronous test waiting indefinitely.
			stop := context.AfterFunc(ctx, func() { _ = reader.Close() })
			defer stop()
			cfg := &config.Config{}
			cfg.Gateway.OpenAIWS.ReadTimeoutSeconds = 1
			if transport == "ws_http_bridge" || transport == "passthrough" {
				cfg.Gateway.StreamDataIntervalTimeout = 1
			}
			if transport == "native_keepalive" {
				cfg.Gateway.StreamKeepaliveInterval = 30
			}
			svc := &OpenAIGatewayService{cfg: cfg, toolCorrector: NewCodexToolCorrector()}
			account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth, Concurrency: 1}
			go func() {
				_, _ = io.WriteString(writer, "event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"status\":\"failed\",\n")
			}()
			resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: reader}
			var err error
			start := time.Now()
			wantMessage := "Upstream response failed"
			switch transport {
			case "ws_http_bridge":
				svc.httpUpstream = &httpUpstreamRecorder{resp: resp}
				payload := []byte(`{"type":"response.create","model":"gpt-5","input":"hi"}`)
				var writes [][]byte
				_, err = svc.proxyOpenAIWSHTTPBridgeTurn(ctx, c, account, "sk-test", payload, len(payload), "gpt-5", "", "", "", "", 1, nil, func(message []byte) error {
					writes = append(writes, append([]byte(nil), message...))
					return nil
				})
				require.Empty(t, writes)
				wantMessage = "upstream error event"
			case "passthrough":
				_, err = svc.handleStreamingResponsePassthrough(ctx, resp, c, account, start, "gpt-5", "gpt-5")
			default:
				_, err = svc.handleStreamingResponse(ctx, resp, c, account, start, "gpt-5", "gpt-5")
			}
			require.NoError(t, ctx.Err(), "lookahead must finish before the outer deadline")
			var failure *UpstreamFailoverError
			require.ErrorAs(t, err, &failure)
			require.Equal(t, http.StatusBadGateway, failure.StatusCode)
			require.JSONEq(t, fmt.Sprintf(`{"error":{"type":"upstream_error","message":%q}}`, wantMessage), string(failure.ResponseBody))
			require.Empty(t, failure.OpenAIPolicyCode)
			require.Empty(t, OpenAIPolicyRejection(c))
			require.False(t, failure.SafeToFailoverAfterWrite)
			require.True(t, failure.ShouldRetryNextAccount())
			require.True(t, failure.ShouldReportAccountScheduleFailure())
			require.Empty(t, rec.Body.String())
		})
	}
}

func TestOpenAIPolicyRejectionWSBridgeLookaheadDoesNotTimeoutCompleteOrdinaryFrames(t *testing.T) {
	c, _ := newOpenAIUpstreamErrorTestContext(t)
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	reader, writer := io.Pipe()
	defer reader.Close()
	defer writer.Close()
	cfg := &config.Config{Gateway: config.GatewayConfig{StreamDataIntervalTimeout: 1}}
	svc := &OpenAIGatewayService{cfg: cfg, httpUpstream: &httpUpstreamRecorder{resp: &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: reader}}}
	account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeAPIKey, Concurrency: 1}
	payload := []byte(`{"type":"response.create","model":"gpt-5","input":"hi"}`)
	go func() {
		_, _ = io.WriteString(writer, `data: {"type":"response.created","response":{"id":"r","created_at":123}}`+"\n\n")
		// The previous bridge had no interval timeout for complete frames.
		// The new continuation bound must therefore not close this response.
		time.Sleep(1200 * time.Millisecond)
		_, _ = io.WriteString(writer, `data: {"type":"response.completed","response":{"id":"r","created_at":123,"status":"completed","output":[],"usage":{"input_tokens":3,"output_tokens":2}}}`+"\n\n")
	}()
	var writes [][]byte
	result, err := svc.proxyOpenAIWSHTTPBridgeTurn(ctx, c, account, "sk-test", payload, len(payload), "gpt-5", "", "", "", "", 1, nil, func(message []byte) error {
		writes = append(writes, append([]byte(nil), message...))
		return nil
	})
	require.NoError(t, err)
	require.NotNil(t, result)
	require.Equal(t, "response.completed", result.UpstreamTerminalEvent)
	require.Equal(t, 3, result.Usage.InputTokens)
	require.Equal(t, 2, result.Usage.OutputTokens)
	require.Len(t, writes, 2)
	require.Empty(t, OpenAIPolicyRejection(c))
}

func TestOpenAIPolicyRejectionPassthroughDefersGenericFailureCooldownUntilOutcome(t *testing.T) {
	for _, tc := range []struct {
		name, terminal, wantMarker string
		wantCooldowns              int
	}{
		{"paired policy", `{"type":"response.failed","response":{"id":"resp_policy","status":"failed","error":{"code":"invalid_prompt","message":"Blocked"}}}`, "invalid_prompt", 0},
		{"paired ordinary", `{"type":"response.failed","response":{"id":"resp_failed","status":"failed","error":{"code":"server_error","message":"Generation failed"}}}`, "", 1},
		{"separate policy", `{"type":"response.incomplete","response":{"id":"resp_policy","status":"incomplete","incomplete_details":{"reason":"content_filter"}}}`, "", 1},
		{"bare error EOF", "", "", 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			controlCtx, cancelControl := context.WithCancelCause(context.Background())
			defer cancelControl(context.Canceled)
			upstream := newStagedPassthroughConn()
			account := passthroughLifecycleAccount()
			ruleAccount := newTempUnschedScopeAccount("", map[string]any{"error_code": float64(http.StatusInternalServerError), "keywords": []any{"Generation failed"}})
			account.Credentials["temp_unschedulable_enabled"] = true
			account.Credentials["temp_unschedulable_rules"] = ruleAccount.Credentials["temp_unschedulable_rules"]
			repo := &tempUnschedScopeRepoStub{}
			svc := newPassthroughLifecycleService(passthroughLifecycleConfig(), upstream)
			svc.rateLimitService = NewRateLimitService(repo, nil, svc.cfg, nil, nil)
			seen := make(chan string, 2)
			server, serverErr := startPassthroughLifecycleServerWithHooks(t, controlCtx, svc, account, func(c *gin.Context) *OpenAIWSIngressHooks {
				return &OpenAIWSIngressHooks{AfterTurn: func(_ int, result *OpenAIForwardResult, _ error) {
					if result != nil {
						seen <- OpenAIPolicyRejection(c)
					}
				}}
			})
			defer server.Close()
			client := dialPassthroughLifecycleClient(t, server)
			defer func() { _ = client.CloseNow() }()
			requirePassthroughUpstreamWrite(t, upstream, time.Second)
			upstream.Send(`{"type":"error","error":{"code":"server_error","message":"Generation failed"}}`)
			bare, err := readPassthroughLifecycleFrame(t, client, time.Second)
			require.NoError(t, err)
			require.Equal(t, "server_error", gjson.GetBytes(bare, "error.code").String())
			if tc.terminal != "" {
				upstream.Send(tc.terminal)
				terminal, err := readPassthroughLifecycleFrame(t, client, time.Second)
				require.NoError(t, err)
				require.Equal(t, gjson.Get(tc.terminal, "type").String(), gjson.GetBytes(terminal, "type").String())
			} else {
				upstream.Fail(errors.New("upstream disconnected"))
			}
			select {
			case code := <-seen:
				require.Equal(t, tc.wantMarker, code)
			case <-time.After(time.Second):
				t.Fatal("turn outcome was not reported")
			}
			if tc.name == "separate policy" {
				select {
				case code := <-seen:
					require.Equal(t, "content_filter", code)
				case <-time.After(time.Second):
					t.Fatal("second turn outcome was not reported")
				}
			}
			_ = client.CloseNow()
			select {
			case <-serverErr:
			case <-time.After(3 * time.Second):
				t.Fatal("relay did not exit")
			}
			require.Len(t, repo.modelRateLimitCalls, tc.wantCooldowns)
			if tc.wantCooldowns != 0 {
				require.Equal(t, "gpt-5.1", repo.modelRateLimitCalls[0].scope)
			}
			require.Zero(t, repo.tempCalls)
		})
	}
}
