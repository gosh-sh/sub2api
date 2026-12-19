//go:build unit

package service

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func TestOpenAIPolicyRejectionChatFallbackPreservesEnvelope(t *testing.T) {
	gin.SetMode(gin.TestMode)
	for _, route := range []string{"responses", "messages"} {
		for _, stream := range []bool{false, true} {
			for _, tt := range []struct {
				name, platform, upstreamCode, finishReason, wantCode string
			}{
				{"policy", PlatformOpenAI, "invalid_prompt", "", "invalid_prompt"},
				{"ordinary", PlatformOpenAI, "server_error", "", ""},
				{"grok", PlatformGrok, "invalid_prompt", "", ""},
				{"content_filter", PlatformOpenAI, "", "content_filter", "content_filter"},
				{"ordinary_finish", PlatformOpenAI, "", "stop", ""},
				{"grok_content_filter", PlatformGrok, "", "content_filter", ""},
			} {
				t.Run(fmt.Sprintf("%s/stream=%t/%s", route, stream, tt.name), func(t *testing.T) {
					payload := fmt.Sprintf(`{"id":"chatcmpl_policy","created":123,"model":"gpt-5.4","error":{"code":%q,"message":"Please try again","type":"invalid_request_error"},"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}`, tt.upstreamCode)
					if tt.finishReason != "" {
						deltaField := "message"
						if stream {
							deltaField = "delta"
						}
						payload = fmt.Sprintf(`{"id":"chatcmpl_policy","created":123,"model":"gpt-5.4","choices":[{"index":0,%q:{"content":""},"finish_reason":%q}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}`, deltaField, tt.finishReason)
					}
					contentType, responseBody := "application/json", payload
					if stream {
						contentType = "text/event-stream"
						responseBody = "data: " + payload + "\n\ndata: [DONE]\n\n"
					}
					rec := httptest.NewRecorder()
					c, _ := gin.CreateTestContext(rec)
					var body []byte
					if route == "responses" {
						body = []byte(fmt.Sprintf(`{"model":"gpt-5.4","input":"hello","stream":%t}`, stream))
					} else {
						body = []byte(fmt.Sprintf(`{"model":"gpt-5.4","max_tokens":32,"messages":[{"role":"user","content":"hello"}],"stream":%t}`, stream))
					}
					c.Request = httptest.NewRequest(http.MethodPost, "/v1/"+route, bytes.NewReader(body))
					c.Request.Header.Set("Content-Type", "application/json")
					upstream := &httpUpstreamRecorder{resp: &http.Response{
						StatusCode: http.StatusOK,
						Header:     http.Header{"Content-Type": []string{contentType}},
						Body:       io.NopCloser(strings.NewReader(responseBody)),
					}}
					svc := &OpenAIGatewayService{cfg: rawChatCompletionsTestConfig(), httpUpstream: upstream}
					account := forceChatResponsesFallbackAccount()
					account.Platform = tt.platform
					var result *OpenAIForwardResult
					var err error
					if tt.platform == PlatformGrok {
						// Grok has its own outbound authentication and routing.
						// Exercise the shared converter without changing that routing.
						switch {
						case route == "responses" && stream:
							result, err = svc.streamChatCompletionsAsResponses(c, upstream.resp, account, "gpt-5.4", nil, nil, false, nil, "gpt-5.4", "gpt-5.4", nil, nil, time.Now())
						case route == "responses":
							result, err = svc.bufferChatCompletionsAsResponses(c, upstream.resp, account, "gpt-5.4", nil, nil, false, nil, "gpt-5.4", "gpt-5.4", nil, nil, time.Now())
						case stream:
							result, err = svc.streamChatCompletionsAsAnthropic(c, upstream.resp, account, "gpt-5.4", "gpt-5.4", "gpt-5.4", nil, nil, time.Now())
						default:
							result, err = svc.bufferChatCompletionsAsAnthropic(c, upstream.resp, account, "gpt-5.4", "gpt-5.4", "gpt-5.4", nil, nil, time.Now())
						}
					} else if route == "responses" {
						result, err = svc.Forward(context.Background(), c, account, body)
					} else {
						result, err = svc.ForwardAsAnthropic(context.Background(), c, account, body, "", "")
					}
					require.NoError(t, err)
					require.NotNil(t, result)
					require.Equal(t, http.StatusOK, rec.Code)
					require.Equal(t, stream, result.Stream)
					require.Equal(t, 3, result.Usage.InputTokens)
					require.Equal(t, 2, result.Usage.OutputTokens)
					require.Equal(t, tt.wantCode, OpenAIPolicyRejection(c))
					require.NotContains(t, rec.Body.String(), "Please try again")
					var terminal, codePath string
					if stream {
						terminalType := "response.completed"
						codePath = "response.error"
						if route == "messages" {
							terminalType, codePath = "message_stop", "error"
						}
						for _, line := range strings.Split(rec.Body.String(), "\n") {
							payload, ok := extractOpenAISSEDataLine(line)
							if ok && gjson.Get(payload, "type").String() == terminalType {
								terminal = payload
							}
						}
						require.NotEmpty(t, terminal, rec.Body.String())
						if route == "responses" {
							require.Equal(t, "completed", gjson.Get(terminal, "response.status").String())
							require.Contains(t, rec.Body.String(), "data: [DONE]")
						} else {
							require.Contains(t, rec.Body.String(), `"stop_reason":"end_turn"`)
						}
					} else {
						terminal, codePath = rec.Body.String(), "error"
						if route == "responses" {
							require.Equal(t, "completed", gjson.Get(terminal, "status").String())
						} else {
							require.Equal(t, "message", gjson.Get(terminal, "type").String())
							require.Equal(t, "end_turn", gjson.Get(terminal, "stop_reason").String())
						}
					}
					if tt.wantCode == "" {
						require.False(t, gjson.Get(terminal, codePath).Exists())
					} else {
						require.JSONEq(t, fmt.Sprintf(`{"code":%q}`, tt.wantCode), gjson.Get(terminal, codePath).Raw)
					}
				})
			}
		}
	}
}

func TestOpenAIPolicyRejectionChatFallbackNamedErrorAndRecovery(t *testing.T) {
	for _, tt := range []struct {
		name, tail, wantCode string
	}{
		{"named policy", "", "invalid_prompt"},
		{"ordinary terminal error", `data: {"error":{"code":"rate_limit_exceeded"}}` + "\n\n", ""},
		{"successful terminal", `data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}` + "\n\n", ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			body := "event: error\ndata: " + `{"type":"invalid_request_error","code":"invalid_prompt","message":"Please try again"}` + "\n\n" + tt.tail + "data: [DONE]\n\n"
			c, rec := newOpenAIUpstreamErrorTestContext(t)
			svc := &OpenAIGatewayService{cfg: rawChatCompletionsTestConfig()}
			resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
			_, err := svc.streamChatCompletionsAsResponses(c, resp, rawChatCompletionsTestAccount(), "gpt-5.4", nil, nil, false, nil, "gpt-5.4", "gpt-5.4", nil, nil, time.Now())
			require.NoError(t, err)
			require.Equal(t, http.StatusOK, rec.Code)
			require.Equal(t, tt.wantCode, OpenAIPolicyRejection(c))
			require.Contains(t, rec.Body.String(), "event: response.completed")
			if tt.wantCode == "" {
				require.NotContains(t, rec.Body.String(), `"code":"invalid_prompt"`)
			} else {
				require.Contains(t, rec.Body.String(), `"error":{"code":"invalid_prompt"}`)
			}
		})
	}
}

func TestOpenAIPolicyRejectionChatFallbackInterruptedMessagesStreamKeepsCode(t *testing.T) {
	c, rec := newOpenAIUpstreamErrorTestContext(t)
	svc := &OpenAIGatewayService{cfg: rawChatCompletionsTestConfig()}
	body := "data: " + `{"error":{"code":"invalid_prompt","message":"Please try again"}}` + "\n\n"
	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       &errTailReader{data: []byte(body), err: io.ErrUnexpectedEOF},
	}
	_, err := svc.streamChatCompletionsAsAnthropic(c, resp, rawChatCompletionsTestAccount(), "gpt-5.4", "gpt-5.4", "gpt-5.4", nil, nil, time.Now())
	require.ErrorIs(t, err, io.ErrUnexpectedEOF)
	require.Equal(t, http.StatusOK, rec.Code)
	require.Contains(t, rec.Body.String(), "event: message_start")
	require.NotContains(t, rec.Body.String(), "event: message_stop")
	require.Contains(t, rec.Body.String(), `"error":{"code":"invalid_prompt"}`)
	require.Equal(t, "invalid_prompt", OpenAIPolicyRejection(c))
}

func TestOpenAIPolicyRejectionRawChatContentFilterPreservesWire(t *testing.T) {
	for _, platform := range []string{PlatformOpenAI, PlatformGrok} {
		for _, stream := range []bool{false, true} {
			for _, reason := range []string{"content_filter", "stop"} {
				t.Run(fmt.Sprintf("%s/stream=%t/%s", platform, stream, reason), func(t *testing.T) {
					c, rec := newOpenAIUpstreamErrorTestContext(t)
					svc := &OpenAIGatewayService{cfg: rawChatCompletionsTestConfig()}
					account := rawChatCompletionsTestAccount()
					account.Platform = platform
					const usage = `"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}`
					body := fmt.Sprintf(`{"model":"gpt-5.4","choices":[{"index":0,"message":{"content":""},"finish_reason":%q},{"index":1,"message":{"content":"ok"},"finish_reason":"stop"}],%s}`, reason, usage)
					contentType := "application/json"
					if stream {
						contentType = "text/event-stream"
						body = fmt.Sprintf("data: "+`{"model":"gpt-5.4","choices":[{"index":0,"delta":{},"finish_reason":%q}]}`+"\n\ndata: "+`{"choices":[{"index":1,"delta":{"content":"ok"},"finish_reason":"stop"}],%s}`+"\n\ndata: [DONE]\n\n", reason, usage)
					}
					resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{contentType}}, Body: io.NopCloser(strings.NewReader(body))}
					var result *OpenAIForwardResult
					var err error
					if stream {
						result, err = svc.streamRawChatCompletions(c, resp, account, "gpt-5.4", "gpt-5.4", "gpt-5.4", nil, nil, time.Now(), 0)
					} else {
						result, err = svc.bufferRawChatCompletions(c, resp, account, "gpt-5.4", "gpt-5.4", "gpt-5.4", nil, nil, time.Now())
					}
					require.NoError(t, err)
					require.NotNil(t, result)
					require.Equal(t, http.StatusOK, rec.Code)
					require.Equal(t, body, rec.Body.String())
					require.Equal(t, 3, result.Usage.InputTokens)
					require.Equal(t, 2, result.Usage.OutputTokens)
					if platform == PlatformOpenAI && reason == "content_filter" {
						require.Equal(t, "content_filter", OpenAIPolicyRejection(c))
					} else {
						require.Empty(t, OpenAIPolicyRejection(c))
					}
				})
			}
		}
	}
}

func TestOpenAIPolicyRejectionChatFallbackMultilineErrorPreservesOriginalConversion(t *testing.T) {
	for _, route := range []string{"responses", "messages"} {
		for _, tt := range []struct{ platform, code, tail, wantCode string }{
			{PlatformOpenAI, "invalid_prompt", "", "invalid_prompt"},
			{PlatformOpenAI, "server_error", "", ""},
			{PlatformOpenAI, "invalid_prompt", `data: {"error":{` + "\ndata: " + `"code":"rate_limit_exceeded"}}` + "\n\n", ""},
			{PlatformGrok, "invalid_prompt", "", ""},
		} {
			t.Run(route+"/"+tt.platform+"/"+tt.code+"/"+tt.wantCode, func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				svc := &OpenAIGatewayService{cfg: rawChatCompletionsTestConfig()}
				account := rawChatCompletionsTestAccount()
				account.Platform = tt.platform
				body := "event: error\ndata: {\"error\":{\ndata: " + fmt.Sprintf(`"code":%q,"message":"Please try again","type":"invalid_request_error"}}`, tt.code) + "\n\n" + tt.tail +
					`data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}` + "\n\ndata: [DONE]\n\n"
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
				var result *OpenAIForwardResult
				var err error
				if route == "responses" {
					result, err = svc.streamChatCompletionsAsResponses(c, resp, account, "gpt-5.4", nil, nil, false, nil, "gpt-5.4", "gpt-5.4", nil, nil, time.Now())
				} else {
					result, err = svc.streamChatCompletionsAsAnthropic(c, resp, account, "gpt-5.4", "gpt-5.4", "gpt-5.4", nil, nil, time.Now())
				}
				require.NoError(t, err)
				require.NotNil(t, result)
				require.Equal(t, http.StatusOK, rec.Code)
				require.Equal(t, 3, result.Usage.InputTokens)
				require.Equal(t, 2, result.Usage.OutputTokens)
				require.Equal(t, tt.wantCode, OpenAIPolicyRejection(c))
				terminalType, codePath := "response.completed", "response.error.code"
				if route == "messages" {
					terminalType, codePath = "message_stop", "error.code"
				}
				terminal := ""
				forEachOpenAISSEFrame(rec.Body.String(), func(eventType string, payload []byte) {
					if eventType == terminalType {
						terminal = string(payload)
					}
				})
				require.NotEmpty(t, terminal, rec.Body.String())
				require.Equal(t, tt.wantCode, gjson.Get(terminal, codePath).String())
				if tt.wantCode == "" {
					require.False(t, gjson.Get(terminal, codePath).Exists())
				}
			})
		}
	}
}
