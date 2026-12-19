//go:build unit

package service

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

// Cancellation and incomplete events share the same policy decision even when
// the existing transport projects them to different response formats.
func TestOpenAIPolicyRejectionSelectedTerminalContract(t *testing.T) {
	tests := []struct {
		eventType, status, reason, outerCode, innerCode, wantPolicy string
	}{
		{"response.cancelled", "cancelled", "", "", "request_cancelled", ""},
		{"response.canceled", "canceled", "", "", "request_cancelled", ""},
		{"response.cancelled", "cancelled", "", "invalid_prompt", "server_error", "invalid_prompt"},
		{"response.done", "cancelled", "", "", "request_cancelled", ""},
		{"response.done", "cancelled", "", "invalid_prompt", "server_error", "invalid_prompt"},
		{"response.incomplete", "incomplete", "max_output_tokens", "", "", ""},
		{"response.incomplete", "incomplete", "content_filter", "", "", "content_filter"},
		{"response.done", "incomplete", "max_output_tokens", "", "", ""},
		{"response.done", "incomplete", "content_filter", "", "", "content_filter"},
		{"response.completed", "completed", "", "", "", ""},
		{"response.completed", "incomplete", "content_filter", "", "", "content_filter"},
	}
	for _, transport := range []string{"native_buffered", "passthrough_buffered", "native_stream", "passthrough_stream", "ws_http_bridge"} {
		for _, tc := range tests {
			for _, multiline := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/%s/%s/%s/%s/multiline=%t", transport, tc.eventType, tc.status, tc.reason, tc.outerCode, multiline), func(t *testing.T) {
					c, rec := newOpenAIUpstreamErrorTestContext(t)
					svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
					account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth, Concurrency: 1}
					body := `data: {"type":"response.output_text.delta","delta":"partial"}` + "\n\nevent: error\ndata: " +
						`{"type":"invalid_request_error","code":"bio_policy","message":"Blocked"}` + "\n\n"
					frame := fmt.Sprintf(`{"type":%q,"code":%q,"response":{"id":"r","object":"response","created_at":123,"status":%q,"output":[],"usage":{"input_tokens":3,"output_tokens":2}`, tc.eventType, tc.outerCode, tc.status)
					if tc.innerCode != "" {
						frame += fmt.Sprintf(`,"error":{"code":%q,"message":"Terminal message"}`, tc.innerCode)
					}
					if tc.reason != "" {
						frame += fmt.Sprintf(`,"incomplete_details":{"reason":%q}`, tc.reason)
					}
					frame += "}}"
					if multiline {
						frame = strings.Replace(frame, `,"usage":`, ",\ndata: \"usage\":", 1)
					}
					body += "event: " + tc.eventType + "\ndata: " + frame + "\n\n"
					resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
					var err error
					var wsMessages [][]byte
					var buffered bool
					switch transport {
					case "native_buffered":
						buffered = true
						result, e := svc.handleSSEToJSON(resp, c, account, []byte(body), "gpt-5", "gpt-5")
						err = e
						if err == nil {
							require.Equal(t, 3, result.OpenAIUsage.InputTokens)
							require.Equal(t, 2, result.OpenAIUsage.OutputTokens)
						}
					case "passthrough_buffered":
						buffered = true
						result, e := svc.handlePassthroughSSEToJSON(resp, c, account, []byte(body), "gpt-5", "gpt-5")
						err = e
						if err == nil {
							require.Equal(t, 3, result.OpenAIUsage.InputTokens)
							require.Equal(t, 2, result.OpenAIUsage.OutputTokens)
						}
					case "native_stream":
						_, err = svc.handleStreamingResponse(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
					case "passthrough_stream":
						_, err = svc.handleStreamingResponsePassthrough(context.Background(), resp, c, account, time.Now(), "gpt-5", "gpt-5")
					case "ws_http_bridge":
						svc.httpUpstream = &httpUpstreamRecorder{resp: resp}
						payload := []byte(`{"type":"response.create","model":"gpt-5","input":"hi"}`)
						_, err = svc.proxyOpenAIWSHTTPBridgeTurn(context.Background(), c, account, "sk-test", payload, len(payload), "gpt-5", "", "", "", "", 2, nil, func(message []byte) error {
							wsMessages = append(wsMessages, append([]byte(nil), message...))
							return nil
						})
					}
					require.NoError(t, err)
					require.Equal(t, tc.wantPolicy, OpenAIPolicyRejection(c))
					if transport != "ws_http_bridge" {
						require.Equal(t, http.StatusOK, rec.Code)
					}
					// The legacy streaming readers may forward the original partial
					// ordinary wire bytes. For a recognized policy terminal verify
					// the client sees a complete machine-readable response.
					if buffered {
						require.Equal(t, tc.status, gjson.Get(rec.Body.String(), "status").String())
						if tc.innerCode != "" {
							wantCode := tc.innerCode
							if tc.outerCode != "" {
								wantCode = tc.wantPolicy
							}
							require.Equal(t, wantCode, gjson.Get(rec.Body.String(), "error.code").String())
						}
					} else if tc.wantPolicy != "" {
						var terminal string
						if transport == "ws_http_bridge" {
							for _, message := range wsMessages {
								if gjson.GetBytes(message, "type").String() == tc.eventType && gjson.ValidBytes(message) {
									terminal = string(message)
								}
							}
						} else {
							forEachOpenAISSEFrame(rec.Body.String(), func(eventType string, payload []byte) {
								if eventType == tc.eventType && gjson.ValidBytes(payload) {
									terminal = string(payload)
								}
							})
						}
						require.NotEmpty(t, terminal, rec.Body.String())
						if tc.outerCode != "" {
							require.Equal(t, tc.wantPolicy, gjson.Get(terminal, "response.error.code").String())
						} else {
							require.Equal(t, tc.wantPolicy, gjson.Get(terminal, "response.incomplete_details.reason").String())
						}
					}
				})
			}
		}
	}
}

func TestOpenAIPolicyRejectionBufferedSelectsOriginalFirstCompletedResponse(t *testing.T) {
	for _, passthrough := range []bool{false, true} {
		for _, firstPolicy := range []bool{false, true} {
			t.Run(fmt.Sprintf("passthrough=%t/first_policy=%t", passthrough, firstPolicy), func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				first := `data: {"type":"response.completed","response":{"id":"first","object":"response","created_at":123,"status":"completed","output":[],"usage":{"input_tokens":3,"output_tokens":2}}}`
				last := `data: {"type":"response.cancelled","code":"invalid_prompt","response":{"id":"last","status":"cancelled","error":{"code":"server_error"},"output":[]}}`
				wantPolicy := ""
				if firstPolicy {
					first = `data: {"type":"response.done","code":"bio_policy","response":{"id":"first","object":"response","created_at":123,"status":"incomplete","incomplete_details":{"reason":"content_filter"},"error":{"code":"server_error"},"output":[],"usage":{"input_tokens":3,"output_tokens":2}}}`
					last = `data: {"type":"response.cancelled","response":{"id":"last","status":"cancelled","output":[]}}`
					wantPolicy = "bio_policy"
				}
				body := first + "\n\n" + last + "\n\n"
				svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
				account := &Account{Platform: PlatformOpenAI, Type: AccountTypeOAuth}
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}}
				var err error
				if passthrough {
					_, err = svc.handlePassthroughSSEToJSON(resp, c, account, []byte(body), "gpt-5", "gpt-5")
				} else {
					_, err = svc.handleSSEToJSON(resp, c, account, []byte(body), "gpt-5", "gpt-5")
				}
				require.NoError(t, err)
				require.Equal(t, http.StatusOK, rec.Code)
				require.Equal(t, "first", gjson.Get(rec.Body.String(), "id").String())
				require.Equal(t, 3, int(gjson.Get(rec.Body.String(), "usage.input_tokens").Int()))
				require.Equal(t, wantPolicy, OpenAIPolicyRejection(c))
				if firstPolicy {
					require.Equal(t, wantPolicy, gjson.Get(rec.Body.String(), "error.code").String())
				}
			})
		}
	}
}

func TestOpenAIPolicyRejectionImagesCancellationContract(t *testing.T) {
	for _, transport := range []string{"buffered", "responses_stream", "direct_stream", "raw_stream"} {
		for _, code := range []string{"request_cancelled", "invalid_prompt"} {
			t.Run(transport+"/"+code, func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				body := `data: {"type":"error","code":"bio_policy","message":"Blocked"}` + "\n\n" +
					fmt.Sprintf(`data: {"type":"response.cancelled","response":{"id":"r","status":"cancelled","output":[],"error":{"code":%q,"message":"Cancelled"}}}`, code) + "\n\n"
				svc := &OpenAIGatewayService{cfg: &config.Config{}}
				account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
				wantPolicy := ""
				if code == "invalid_prompt" {
					wantPolicy = code
				}
				var err error
				switch transport {
				case "buffered":
					_, _, _, err = svc.handleOpenAIImagesOAuthNonStreamingResponse(resp, c, "b64_json", "gpt-image-1", account)
					var failure *UpstreamFailoverError
					require.ErrorAs(t, err, &failure)
					require.Equal(t, http.StatusBadGateway, failure.StatusCode)
					require.Equal(t, wantPolicy, failure.OpenAIPolicyCode)
					require.Equal(t, wantPolicy == "", failure.ShouldRetryNextAccount())
					require.Equal(t, wantPolicy == "", failure.ShouldReportAccountScheduleFailure())
				case "responses_stream":
					_, _, _, _, err = svc.handleOpenAIImagesOAuthStreamingResponse(resp, c, time.Now(), "b64_json", "image_generation", "gpt-image-1", account)
					require.EqualError(t, err, "stream disconnected before image generation completed")
					if wantPolicy == "" {
						require.NotContains(t, rec.Body.String(), `"code":"bio_policy"`)
					} else {
						require.Contains(t, rec.Body.String(), `"code":"invalid_prompt"`)
					}
				case "direct_stream":
					_, _, _, _, err = svc.handleOpenAIImagesStreamingResponse(resp, c, time.Now(), &OpenAIImagesRequest{Model: "gpt-image-1", ResponseFormat: "b64_json"}, account)
					require.Error(t, err)
				case "raw_stream":
					account.Type = AccountTypeAPIKey
					_, _, _, _, err = svc.handleOpenAIImagesStreamingResponse(resp, c, time.Now(), nil, account)
					require.NoError(t, err)
					require.Equal(t, body, rec.Body.String())
				}
				require.Equal(t, wantPolicy, OpenAIPolicyRejection(c))
			})
		}
	}
}

func TestOpenAIPolicyRejectionOrdinaryFailureDoesNotWaitForContinuation(t *testing.T) {
	const eventPrefix = "event: response.failed\ndata: " + `{"type":"response.failed","response":{"status":"failed",`
	const bareErrorPrefix = "event: error\ndata: " + `{"type":"error","response":{"status":"failed",`
	const ordinaryError = `"error":{"code":"rate_limit_exceeded","type":"rate_limit_error","message":"Rate limit reached"},`
	const tail = `data: "usage":{"input_tokens":3,"output_tokens":0}}}` + "\n\n"
	const barePolicy = `data: {"type":"error","error":{"code":"bio_policy","message":"Blocked"}}` + "\n\n"
	tests := []struct {
		name       string
		steps      []string
		wantReads  int
		wantPolicy string
		message    string
	}{
		{"ordinary", []string{eventPrefix + ordinaryError + "\n", tail}, 1, "", "Rate limit reached"},
		{"ordinary_bare_error", []string{bareErrorPrefix + ordinaryError + "\n", tail}, 1, "", "Rate limit reached"},
		{"supersedes_bare_policy", []string{barePolicy + eventPrefix + ordinaryError + "\n", tail}, 1, "", "Rate limit reached"},
		{"ordinary_code_in_continuation", []string{eventPrefix + "\n", "data: " + ordinaryError + "\n", tail}, 2, "", ""},
		{"generic_code_with_later_policy", []string{
			eventPrefix + `"error":{"code":"server_error","message":"Please try again..."},` + "\n",
			`data: "usage":{"input_tokens":3,"output_tokens":0}},"code":"invalid_prompt"}` + "\n\n",
		}, 2, "invalid_prompt", "Please try again..."},
	}
	for _, transport := range []string{"native_sync", "passthrough", "ws_http_bridge"} {
		for _, tc := range tests {
			t.Run(transport+"/"+tc.name, func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
				account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth, Concurrency: 1}
				reader := &policyRawReadSteps{steps: tc.steps}
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(reader)}
				ctx := context.Background()
				wantMessage := tc.message
				var err error
				wsWrites := 0
				switch transport {
				case "native_sync":
					_, err = svc.handleStreamingResponse(ctx, resp, c, account, time.Now(), "gpt-5", "gpt-5")
				case "passthrough":
					_, err = svc.handleStreamingResponsePassthrough(ctx, resp, c, account, time.Now(), "gpt-5", "gpt-5")
				case "ws_http_bridge":
					svc.httpUpstream = &httpUpstreamRecorder{resp: resp}
					payload := []byte(`{"type":"response.create","model":"gpt-5","input":"hi"}`)
					_, err = svc.proxyOpenAIWSHTTPBridgeTurn(ctx, c, account, "sk-test", payload, len(payload), "gpt-5", "", "", "", "", 1, nil, func([]byte) error {
						wsWrites++
						return nil
					})
					if wantMessage == "" {
						wantMessage = "upstream error event"
					}
				}
				if wantMessage == "" {
					wantMessage = "Upstream response failed"
				}
				var failure *UpstreamFailoverError
				require.ErrorAs(t, err, &failure)
				require.Equal(t, tc.wantReads, reader.index, "unexpected read ahead before the legacy failure handler")
				require.Equal(t, http.StatusBadGateway, failure.StatusCode)
				require.JSONEq(t, fmt.Sprintf(`{"error":{"type":"upstream_error","message":%q}}`, wantMessage), string(failure.ResponseBody))
				require.Equal(t, tc.wantPolicy, OpenAIPolicyRejection(c))
				require.Equal(t, tc.wantPolicy, failure.OpenAIPolicyCode)
				require.Equal(t, tc.wantPolicy == "", failure.ShouldRetryNextAccount())
				require.Equal(t, tc.wantPolicy == "", failure.ShouldReportAccountScheduleFailure())
				require.False(t, c.Writer.Written())
				require.Empty(t, rec.Body.String())
				require.Zero(t, wsWrites)
			})
		}
	}
}

func TestOpenAIPolicyRejectionOrdinaryFailureDoesNotWaitInNativeAsync(t *testing.T) {
	for _, eventType := range []string{"response.failed", "error"} {
		t.Run(eventType, func(t *testing.T) {
			c, rec := newOpenAIUpstreamErrorTestContext(t)
			cfg := &config.Config{}
			cfg.Gateway.StreamKeepaliveInterval = 30
			svc := &OpenAIGatewayService{cfg: cfg, toolCorrector: NewCodexToolCorrector()}
			account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth, Concurrency: 1}
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
			defer cancel()
			reader, writer := io.Pipe()
			defer reader.Close()
			defer writer.Close()
			stop := context.AfterFunc(ctx, func() { _ = reader.Close() })
			defer stop()
			// The asynchronous scanner may attempt another read. Leave it blocked on
			// the pipe; the failure handler must still return without waiting for it.
			go func() {
				_, _ = io.WriteString(writer, "event: "+eventType+"\ndata: "+fmt.Sprintf(`{"type":%q,"response":{"status":"failed","error":{"code":"rate_limit_exceeded","type":"rate_limit_error","message":"Rate limit reached"},`, eventType)+"\n")
			}()
			resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: reader}
			_, err := svc.handleStreamingResponse(ctx, resp, c, account, time.Now(), "gpt-5", "gpt-5")
			require.NoError(t, ctx.Err(), "ordinary failure must complete without waiting for the stalled SSE continuation")
			var failure *UpstreamFailoverError
			require.ErrorAs(t, err, &failure)
			require.Equal(t, http.StatusBadGateway, failure.StatusCode)
			require.JSONEq(t, `{"error":{"type":"upstream_error","message":"Rate limit reached"}}`, string(failure.ResponseBody))
			require.Empty(t, OpenAIPolicyRejection(c))
			require.Empty(t, failure.OpenAIPolicyCode)
			require.True(t, failure.ShouldRetryNextAccount())
			require.True(t, failure.ShouldReportAccountScheduleFailure())
			require.False(t, c.Writer.Written())
			require.Empty(t, rec.Body.String())
		})
	}
}

// The HTTP bridge finishes on the first physical line of an ordinary terminal
// event. Only an unresolved policy outcome may require reading its continuation.
func TestOpenAIPolicyRejectionOrdinaryTerminalDoesNotWaitForContinuation(t *testing.T) {
	tests := []struct {
		name, eventType, fields string
	}{
		{"completed", "response.completed", `"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}],`},
		{"done", "response.done", `"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}],`},
		{"cancelled", "response.cancelled", `"status":"cancelled","error":{"code":"request_cancelled","message":"Cancelled"},`},
		{"canceled", "response.canceled", `"status":"canceled","error":{"code":"request_cancelled","message":"Cancelled"},`},
		{"incomplete", "response.incomplete", `"status":"incomplete","error":{"code":"max_output_tokens","message":"Output limit reached"},"incomplete_details":{"reason":"max_output_tokens"},`},
		{"done_failed", "response.done", `"status":"failed","error":{"code":"rate_limit_exceeded","type":"rate_limit_error","message":"Rate limit reached"},`},
	}
	const tail = `data: "usage":{"input_tokens":3,"output_tokens":2}}}` + "\n\n"
	for _, tc := range tests {
		for _, transport := range []string{"native_sync", "passthrough", "ws_http_bridge"} {
			t.Run(transport+"/"+tc.name, func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
				account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth, Concurrency: 1}
				prefix := "event: " + tc.eventType + "\ndata: " + fmt.Sprintf(`{"type":%q,"response":{"id":"resp_test","created_at":123,%s`, tc.eventType, tc.fields) + "\n"
				reader := &policyRawReadSteps{steps: []string{prefix, tail}}
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(reader)}
				ctx := context.Background()
				wantReads := 2
				var err error
				switch transport {
				case "native_sync":
					_, err = svc.handleStreamingResponse(ctx, resp, c, account, time.Now(), "gpt-5", "gpt-5")
				case "passthrough":
					_, err = svc.handleStreamingResponsePassthrough(ctx, resp, c, account, time.Now(), "gpt-5", "gpt-5")
				case "ws_http_bridge":
					wantReads = 1
					svc.httpUpstream = &httpUpstreamRecorder{resp: resp}
					payload := []byte(`{"type":"response.create","model":"gpt-5","input":"hi"}`)
					var writes []string
					result, bridgeErr := svc.proxyOpenAIWSHTTPBridgeTurn(ctx, c, account, "sk-test", payload, len(payload), "gpt-5", "", "", "", "", 1, nil, func(message []byte) error {
						writes = append(writes, string(message))
						return nil
					})
					require.NoError(t, bridgeErr)
					require.Equal(t, "resp_test", result.RequestID)
					require.Equal(t, normalizeOpenAIWSTerminalEvent(tc.eventType), result.UpstreamTerminalEvent)
					require.Len(t, writes, 1)
					require.Equal(t, tc.eventType, gjson.Get(writes[0], "type").String())
				}
				require.NoError(t, err)
				require.Equal(t, wantReads, reader.index)
				require.Empty(t, OpenAIPolicyRejection(c))
				if transport != "ws_http_bridge" {
					require.Equal(t, http.StatusOK, rec.Code)
				}
			})
		}
	}
}

func TestOpenAIPolicyRejectionPartialOrdinaryOutcomeRespectsTerminalSelection(t *testing.T) {
	const completed = `{"type":"response.completed","response":{"status":"completed",`
	const cancelled = `{"type":"response.cancelled","response":{"status":"cancelled","error":{"code":"request_cancelled"},`
	const incomplete = `{"type":"response.incomplete","response":{"status":"incomplete","error":{"code":"max_output_tokens"},"incomplete_details":{"reason":"max_output_tokens"},`
	for _, tc := range []struct {
		name, prefix    string
		accept, recover bool
		wantPolicy      string
	}{
		{"accepted_completion", completed, true, false, ""},
		{"explicit_empty_status", `{"type":"response.completed","response":{"status":"",`, true, false, ""},
		{"closed_response_without_status", `{"type":"response.done","response":{"id":"resp_test"},`, true, false, ""},
		{"done_cancelled", `{"type":"response.done","response":{"status":"cancelled","error":{"code":"request_cancelled"},`, true, false, ""},
		{"completed_incomplete", `{"type":"response.completed","response":{"status":"incomplete","error":{"code":"max_output_tokens"},"incomplete_details":{"reason":"max_output_tokens"},`, true, false, ""},
		{"suppressed_completion", completed, false, false, "bio_policy"},
		{"recovered_completion", completed, false, true, ""},
		{"accepted_cancel", cancelled, true, false, ""},
		{"suppressed_cancel", cancelled, false, true, "bio_policy"},
		{"accepted_incomplete", incomplete, true, false, ""},
		{"suppressed_incomplete", incomplete, false, true, "bio_policy"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, _ := newOpenAIUpstreamErrorTestContext(t)
			c.Set(openAIPolicyRejectionKey, "bio_policy")
			account := &Account{Platform: PlatformOpenAI}
			buffer := openAISSEPolicyLineBuffer{enabled: true}
			batch := buffer.add("data: " + tc.prefix)
			require.Equal(t, []string{"data: " + tc.prefix}, batch.lines)
			batch.observe(c, account, false, tc.accept, tc.recover, nil)
			require.Equal(t, tc.wantPolicy, OpenAIPolicyRejection(c))
		})
	}
}

func TestOpenAIPolicyRejectionPartialOutcomeWaitsForUnresolvedPolicy(t *testing.T) {
	for _, tc := range []struct{ name, prefix, tail, wantPolicy string }{
		{"incomplete_reason", `{"type":"response.incomplete","response":{"status":"incomplete","error":{"code":"max_output_tokens"},`, `"incomplete_details":{"reason":"moderation"}}}`, "moderation"},
		{"done_reason", `{"type":"response.done","response":{"status":"incomplete","error":{"code":"max_output_tokens"},`, `"incomplete_details":{"reason":"content_filter"}}}`, "content_filter"},
		{"unknown_terminal_status", `{"type":"response.completed","response":{"error":{"code":"server_error"},`, `"status":"failed"},"code":"invalid_prompt"}`, "invalid_prompt"},
		{"response_not_yet_present", `{"type":"response.completed",`, `"response":{"status":"failed","error":{"code":"invalid_prompt"}}}`, "invalid_prompt"},
		{"cancelled_wrapper", `{"type":"response.cancelled","response":{"status":"cancelled","error":{"code":"server_error"},`, `"usage":{}},"code":"invalid_prompt"}`, "invalid_prompt"},
		{"explicit_policy", `{"type":"response.failed","response":{"status":"failed","error":{"code":"invalid_prompt"},`, `"usage":{}}}`, "invalid_prompt"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, _ := newOpenAIUpstreamErrorTestContext(t)
			account := &Account{Platform: PlatformOpenAI}
			buffer := openAISSEPolicyLineBuffer{enabled: true}
			batch := buffer.add("data: " + tc.prefix)
			require.Empty(t, batch.lines)
			batch = buffer.add("data: " + tc.tail)
			require.Len(t, batch.lines, 2)
			batch.observe(c, account, false, true, false, nil)
			require.Equal(t, tc.wantPolicy, OpenAIPolicyRejection(c))
		})
	}
}

func TestOpenAIPolicyRejectionDataOnlyFieldOrder(t *testing.T) {
	tests := []struct {
		name       string
		steps      []string
		wantPolicy string
	}{
		{"type_last", []string{
			`data: {"response":{"status":"failed","error":{"code":"invalid_prompt","type":"invalid_request_error","message":"Please try again..."}},` + "\n",
			`data: "type":"response.failed"}` + "\n\n",
		}, "invalid_prompt"},
		{"type_and_code_last", []string{
			`data: {"response":{"status":"failed",` + "\n",
			`data: "error":{"code":"invalid_prompt","message":"Please try again..."}},"type":"response.failed"}` + "\n\n",
		}, "invalid_prompt"},
		{"wrapper_code_last", []string{
			`data: {"response":{"status":"failed","error":{"code":"server_error","message":"Please try again..."}},` + "\n",
			`data: "type":"response.failed","code":"invalid_prompt"}` + "\n\n",
		}, "invalid_prompt"},
		{"type_and_generic_error_last", []string{
			`data: {"code":"invalid_prompt","response":{"status":"failed",` + "\n",
			`data: "error":{"code":"server_error","message":"Please try again..."}},"type":"response.failed"}` + "\n\n",
		}, "invalid_prompt"},
		{"named_error_category", []string{
			"event: error\n" + `data: {"type":"invalid_request_error","code":"invalid_prompt",` + "\n",
			`data: "message":"Please try again..."}` + "\n\n",
		}, "invalid_prompt"},
		{"data_only_error_category", []string{
			`data: {"type":"invalid_request_error",` + "\n",
			`data: "code":"invalid_prompt","message":"Please try again..."}` + "\n\n",
		}, "invalid_prompt"},
		{"complete_error_category", []string{`data: {"type":"invalid_request_error","code":"invalid_prompt","message":"Please try again..."}` + "\n\n"}, "invalid_prompt"},
		{"untyped_error", []string{`data: {"error":{"code":"invalid_prompt","message":"Please try again..."}}` + "\n\n"}, "invalid_prompt"},
		{"untyped_multiline_error", []string{
			`data: {"error":{"code":"server_error","message":"Please try again..."},` + "\n",
			`data: "code":"invalid_prompt"}` + "\n\n",
		}, "invalid_prompt"},
		{"ordinary_type_last", []string{
			`data: {"response":{"status":"failed","error":{"code":"rate_limit_exceeded","message":"Rate limit reached"}},` + "\n",
			`data: "type":"response.failed"}` + "\n\n",
		}, ""},
		{"ordinary_nonterminal_type_last", []string{
			`data: {"delta":"hello",` + "\n",
			`data: "type":"response.output_text.delta"}` + "\n\n",
		}, ""},
		{"ordinary_untyped_error", []string{`data: {"error":{"code":"invalid_function_parameters","message":"Invalid parameters"}}` + "\n\n"}, ""},
		{"ordinary_error_category", []string{
			`data: {"type":"invalid_request_error",` + "\n",
			`data: "code":"invalid_function_parameters","message":"Invalid parameters"}` + "\n\n",
		}, ""},
	}
	for _, tc := range tests {
		for _, transport := range []string{"native", "passthrough", "ws_http_bridge"} {
			t.Run(transport+"/"+tc.name, func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
				account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth, Concurrency: 1}
				reader := &policyRawReadSteps{steps: tc.steps}
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(reader)}
				ctx := context.Background()
				var err error
				var writes []string
				switch transport {
				case "native":
					_, err = svc.handleStreamingResponse(ctx, resp, c, account, time.Now(), "gpt-5", "gpt-5")
				case "passthrough":
					_, err = svc.handleStreamingResponsePassthrough(ctx, resp, c, account, time.Now(), "gpt-5", "gpt-5")
				case "ws_http_bridge":
					svc.httpUpstream = &httpUpstreamRecorder{resp: resp}
					payload := []byte(`{"type":"response.create","model":"gpt-5","input":"hi"}`)
					_, err = svc.proxyOpenAIWSHTTPBridgeTurn(ctx, c, account, "sk-test", payload, len(payload), "gpt-5", "", "", "", "", 1, nil, func(message []byte) error {
						writes = append(writes, string(message))
						return nil
					})
				}
				// With the legacy line-based routing this event is still missing an
				// independently parsed terminal. The observed policy outcome must
				// be retained for ranking and be visible in the client response.
				require.Error(t, err)
				var failure *UpstreamFailoverError
				require.False(t, errors.As(err, &failure))
				require.Equal(t, len(tc.steps), reader.index)
				require.Equal(t, tc.wantPolicy, OpenAIPolicyRejection(c))
				var clientPolicy string
				observeClient := func(payload []byte) {
					if code := OpenAIPolicyCodeFromPayload(payload); code != "" {
						clientPolicy = code
					}
				}
				if transport == "ws_http_bridge" {
					for _, message := range writes {
						observeClient([]byte(message))
					}
					if tc.wantPolicy == "" {
						var wantWrites []string
						for _, step := range tc.steps {
							for _, line := range strings.Split(step, "\n") {
								if data, ok := extractOpenAISSEDataLine(line); ok {
									wantWrites = append(wantWrites, data)
								}
							}
						}
						require.Equal(t, wantWrites, writes)
					}
				} else {
					forEachOpenAISSEDataPayload(rec.Body.String(), observeClient)
					if tc.wantPolicy == "" {
						require.Equal(t, strings.Join(tc.steps, ""), rec.Body.String())
					}
				}
				require.Equal(t, tc.wantPolicy, clientPolicy)
			})
		}
	}
}

func TestOpenAIPolicyRejectionUntypedSSEReleasesOriginalLines(t *testing.T) {
	buffer := openAISSEPolicyLineBuffer{enabled: true}
	c, _ := newOpenAIUpstreamErrorTestContext(t)
	account := &Account{Platform: PlatformOpenAI}
	lines := []string{
		`data: {"response":{"status":"failed",`,
		`: keepalive`,
		`data: "error":{"code":"rate_limit_exceeded","message":"Rate limit reached"}},`,
		`data: "type":"response.failed"}`,
	}
	for _, line := range lines {
		batch := buffer.add(line)
		require.Equal(t, []string{line}, batch.lines)
		require.True(t, buffer.deadline(time.Second).IsZero())
		batch.observe(c, account, false, true, false, nil)
		require.Nil(t, batch.clientLines)
		require.Nil(t, batch.clientPayload)
	}
	require.Empty(t, OpenAIPolicyRejection(c))
	require.Empty(t, buffer.flush().lines)
	// Abandoning a prefix must not replay lines that were already forwarded.
	prefix := `data: {"response":{`
	require.Equal(t, []string{prefix}, buffer.add(prefix).lines)
	require.Empty(t, buffer.flush().lines)
	// A separate complete event after a broken prefix must still proceed.
	require.Equal(t, []string{prefix}, buffer.add(prefix).lines)
	ordinary := `data: {"type":"response.completed","response":{"status":"completed"}}`
	require.Equal(t, []string{ordinary}, buffer.add(ordinary).lines)
}

func TestOpenAIPolicyRejectionProxyCircuitNeutral(t *testing.T) {
	const policy = `data: {"response":{"status":"failed","error":{"code":"invalid_prompt","message":"Please try again..."}},` + "\n" + `data: "type":"response.failed"}` + "\n\n"
	const ordinary = `data: {"response":{"status":"failed","error":{"code":"rate_limit_exceeded","message":"Rate limit reached"}},` + "\n" + `data: "type":"response.failed"}` + "\n\n"
	tests := []struct {
		name, body, wantPolicy             string
		preBlocked, wantBlocked, readError bool
	}{
		{"policy_without_terminal", policy, "invalid_prompt", false, false, false},
		{"ordinary_without_terminal", ordinary, "", false, true, false},
		{"policy_read_error", policy, "invalid_prompt", false, false, true},
		{"ordinary_read_error", ordinary, "", false, true, true},
		{"policy_incomplete", `data: {"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"content_filter"},"usage":{"input_tokens":3,"output_tokens":0}}}` + "\n\n", "content_filter", true, true, false},
		{"ordinary_completed", `data: {"type":"response.completed","response":{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}],"usage":{"input_tokens":3,"output_tokens":2}}}` + "\n\n", "", true, false, false},
	}
	for _, tc := range tests {
		for _, transport := range []string{"native", "passthrough"} {
			t.Run(transport+"/"+tc.name, func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				svc := &OpenAIGatewayService{cfg: &config.Config{}, toolCorrector: NewCodexToolCorrector()}
				svc.openaiProxyStreamCircuit = newOpenAIProxyStreamCircuit(openAIProxyStreamCircuitSettings{
					failureThreshold: 1,
					failureWindow:    time.Minute,
					quarantineTTL:    time.Minute,
					maxEntries:       16,
				})
				proxyID := int64(7)
				account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth, ProxyID: &proxyID, Concurrency: 1}
				ctx := context.Background()
				if tc.preBlocked {
					svc.openaiProxyStreamCircuit.recordFailure(circuitTestKey(account.ID, proxyID), time.Now())
				}
				var body io.ReadCloser = io.NopCloser(strings.NewReader(tc.body))
				if tc.readError {
					body = &openAIResponseFlushReadError{payload: []byte(tc.body), err: io.ErrUnexpectedEOF}
				}
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: body}
				var err error
				if transport == "native" {
					_, err = svc.handleStreamingResponse(ctx, resp, c, account, time.Now(), "gpt-5", "gpt-5")
				} else {
					_, err = svc.handleStreamingResponsePassthrough(ctx, resp, c, account, time.Now(), "gpt-5", "gpt-5")
				}
				if tc.preBlocked {
					require.NoError(t, err)
				} else {
					require.Error(t, err)
				}
				require.Equal(t, tc.wantPolicy, OpenAIPolicyRejection(c))
				require.Equal(t, tc.wantBlocked, svc.isOpenAIProxyStreamQuarantined(ctx, account))
				if tc.readError && transport == "native" {
					var clientCode string
					forEachOpenAISSEFrame(rec.Body.String(), func(eventType string, payload []byte) {
						if eventType == "error" {
							clientCode = gjson.GetBytes(payload, "code").String()
						}
					})
					wantCode, _ := classifyOpenAIUpstreamStreamReadError(io.ErrUnexpectedEOF)
					if tc.wantPolicy != "" {
						wantCode = tc.wantPolicy
					}
					require.Equal(t, wantCode, clientCode)
				}
			})
		}
	}
}

func TestOpenAIPolicyRejectionLookaheadDeadlineNotExtendedByComments(t *testing.T) {
	for _, transport := range []string{"ws_http_bridge", "passthrough", "native_sync", "native_async"} {
		t.Run(transport, func(t *testing.T) {
			c, _ := newOpenAIUpstreamErrorTestContext(t)
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
			defer cancel()
			reader, writer := io.Pipe()
			defer reader.Close()
			defer writer.Close()
			stop := context.AfterFunc(ctx, func() { _ = reader.Close() })
			defer stop()
			cfg := &config.Config{}
			cfg.Gateway.OpenAIWS.ReadTimeoutSeconds = 1
			if transport != "native_sync" {
				cfg.Gateway.StreamDataIntervalTimeout = 1
			}
			svc := &OpenAIGatewayService{cfg: cfg, toolCorrector: NewCodexToolCorrector()}
			account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth, Concurrency: 1}
			go func() {
				if _, err := io.WriteString(writer, "event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"status\":\"failed\",\n"); err != nil {
					return
				}
				ticker := time.NewTicker(250 * time.Millisecond)
				defer ticker.Stop()
				for {
					select {
					case <-ctx.Done():
						return
					case <-ticker.C:
						if _, err := io.WriteString(writer, ":keepalive\n"); err != nil {
							return
						}
					}
				}
			}()
			resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: reader}
			var err error
			wantMessage := "Upstream response failed"
			switch transport {
			case "ws_http_bridge":
				svc.httpUpstream = &httpUpstreamRecorder{resp: resp}
				payload := []byte(`{"type":"response.create","model":"gpt-5","input":"hi"}`)
				_, err = svc.proxyOpenAIWSHTTPBridgeTurn(ctx, c, account, "sk-test", payload, len(payload), "gpt-5", "", "", "", "", 1, nil, func([]byte) error { return nil })
				wantMessage = "upstream error event"
			case "passthrough":
				_, err = svc.handleStreamingResponsePassthrough(ctx, resp, c, account, time.Now(), "gpt-5", "gpt-5")
			default:
				_, err = svc.handleStreamingResponse(ctx, resp, c, account, time.Now(), "gpt-5", "gpt-5")
			}
			require.NoError(t, ctx.Err())
			var failure *UpstreamFailoverError
			require.ErrorAs(t, err, &failure)
			require.Equal(t, http.StatusBadGateway, failure.StatusCode)
			require.JSONEq(t, fmt.Sprintf(`{"error":{"type":"upstream_error","message":%q}}`, wantMessage), string(failure.ResponseBody))
			require.True(t, failure.ShouldRetryNextAccount())
			require.True(t, failure.ShouldReportAccountScheduleFailure())
			require.Empty(t, failure.OpenAIPolicyCode)
		})
	}
}

func TestOpenAIPolicyRejectionLookaheadTimeoutDoesNotAbortLegacyRecovery(t *testing.T) {
	for _, transport := range []string{"native_sync", "native_async", "ws_http_bridge"} {
		t.Run(transport, func(t *testing.T) {
			c, rec := newOpenAIUpstreamErrorTestContext(t)
			ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
			defer cancel()
			reader, writer := io.Pipe()
			defer reader.Close()
			defer writer.Close()
			stop := context.AfterFunc(ctx, func() { _ = reader.Close() })
			defer stop()
			cfg := &config.Config{}
			cfg.Gateway.OpenAIWS.ReadTimeoutSeconds = 1
			if transport == "native_async" {
				cfg.Gateway.StreamKeepaliveInterval = 30
			}
			svc := &OpenAIGatewayService{cfg: cfg, toolCorrector: NewCodexToolCorrector()}
			account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth, Concurrency: 1}
			go func() {
				_, _ = io.WriteString(writer, "event: error\ndata: {\"type\":\"error\",\"error\":{\n")
				time.Sleep(1200 * time.Millisecond)
				_, _ = io.WriteString(writer, `data: "code":"invalid_function_parameters","message":"Ignored preliminary error"}}`+"\n\n"+`data: {"type":"response.completed","response":{"id":"r","created_at":123,"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}],"usage":{"input_tokens":3,"output_tokens":2}}}`+"\n\n")
				_ = writer.Close()
			}()
			resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: reader}
			var err error
			if transport == "ws_http_bridge" {
				svc.httpUpstream = &httpUpstreamRecorder{resp: resp}
				payload := []byte(`{"type":"response.create","model":"gpt-5","input":"hi"}`)
				result, e := svc.proxyOpenAIWSHTTPBridgeTurn(ctx, c, account, "sk-test", payload, len(payload), "gpt-5", "", "", "", "", 1, nil, func([]byte) error { return nil })
				err = e
				if err == nil {
					require.Equal(t, "r", result.RequestID)
					require.Equal(t, "response.completed", result.UpstreamTerminalEvent)
				}
			} else {
				_, err = svc.handleStreamingResponse(ctx, resp, c, account, time.Now(), "gpt-5", "gpt-5")
				if err == nil {
					require.Contains(t, rec.Body.String(), "response.completed")
				}
			}
			require.NoError(t, err)
			require.Empty(t, OpenAIPolicyRejection(c))
		})
	}
}

func TestOpenAIPolicyRejectionCountTokensContract(t *testing.T) {
	for _, anthropic := range []bool{false, true} {
		endpoint, request := "/v1/responses/input_tokens", `{"model":"gpt-5.4","input":"hello"}`
		message := "Upstream request failed"
		if anthropic {
			endpoint, request = "/v1/messages/count_tokens", `{"model":"claude-sonnet-4-5","messages":[{"role":"user","content":"hello"}]}`
			message = "Upstream service temporarily unavailable"
		}
		for _, code := range []string{"invalid_prompt", "server_error"} {
			t.Run(endpoint+"/"+code, func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				c.Request = httptest.NewRequest(http.MethodPost, endpoint, strings.NewReader(request))
				cfg := rawChatCompletionsTestConfig()
				repo := &tempUnschedScopeRepoStub{}
				upstream := &httpUpstreamRecorder{resp: newOpenAIUpstreamErrorResponse(http.StatusBadGateway, fmt.Sprintf(`{"error":{"code":%q,"message":"Please try again..."}}`, code))}
				svc := &OpenAIGatewayService{cfg: cfg, httpUpstream: upstream, rateLimitService: &RateLimitService{cfg: cfg, accountRepo: repo}}
				account := newTempUnschedScopeAccount(TempUnschedScopeAccount, map[string]any{"error_code": float64(http.StatusBadGateway), "keywords": []any{"Please try again"}})
				account.Concurrency = 1
				account.Credentials["api_key"] = "sk-test"
				var err error
				if anthropic {
					account.Credentials["base_url"] = "http://upstream.example"
					err = svc.ForwardCountTokensAsAnthropic(context.Background(), c, account, []byte(request), "gpt-5.4")
				} else {
					err = svc.ForwardResponsesInputTokens(context.Background(), c, account, []byte(request))
				}
				require.Error(t, err)
				require.NotNil(t, upstream.lastReq)
				require.Equal(t, http.StatusBadGateway, rec.Code)
				wantCode := ""
				wantCooldown := 1
				errorObject := fmt.Sprintf(`"type":"upstream_error","message":%q`, message)
				if code == "invalid_prompt" {
					wantCode = code
					wantCooldown = 0
					errorObject += fmt.Sprintf(`,"code":%q`, code)
				}
				wantBody := `{"error":{` + errorObject + `}}`
				if anthropic {
					wantBody = `{"type":"error","error":{` + errorObject + `}}`
				}
				require.JSONEq(t, wantBody, rec.Body.String())
				require.Equal(t, wantCode, OpenAIPolicyRejection(c))
				require.Equal(t, wantCooldown, repo.tempCalls)
				require.Zero(t, repo.errorCalls)
				require.Empty(t, repo.modelRateLimitCalls)
			})
		}
	}
}

func TestOpenAIPolicyRejectionRawMultilineChunkFlushesBeforeNextRead(t *testing.T) {
	for _, platform := range []string{PlatformOpenAI, PlatformGrok} {
		for _, reason := range []string{"stop", "content_filter"} {
			for _, prefix := range []string{`{`, `{"id":"chatcmpl_f","object":"chat.completion.chunk",`} {
				t.Run(platform+"/"+reason+"/"+prefix, func(t *testing.T) {
					c, rec := newOpenAIUpstreamErrorTestContext(t)
					account := rawChatCompletionsTestAccount()
					account.Platform = platform
					svc := &OpenAIGatewayService{cfg: rawChatCompletionsTestConfig()}
					first := rawStreamFlushTestEvent("first")
					full := fmt.Sprintf(`{"id":"chatcmpl_f","object":"chat.completion.chunk","model":"gpt-5.4","choices":[{"index":0,"delta":{},"finish_reason":%q}]}`, reason)
					partial := "data: " + prefix + "\n: keepalive\n"
					rest := "data: " + strings.TrimPrefix(full, prefix) + "\n\ndata: [DONE]\n\n"
					flushed := false
					reader := &policyRawReadSteps{steps: []string{first, partial, rest}, beforeThirdRead: func() {
						flushed = rec.Flushed && rec.Body.String() == first+partial
					}}
					resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(reader)}
					_, err := svc.streamRawChatCompletions(c, resp, account, "gpt-5.4", "gpt-5.4", "gpt-5.4", nil, nil, time.Now(), 0)
					require.NoError(t, err)
					require.True(t, flushed, "already received ordinary data and keepalive must be visible before the next upstream read")
					require.Equal(t, first+partial+rest, rec.Body.String())
					wantCode := ""
					if platform == PlatformOpenAI && reason == "content_filter" {
						wantCode = reason
					}
					require.Equal(t, wantCode, OpenAIPolicyRejection(c))
				})
			}
		}
	}
}

func TestOpenAIPolicyRejectionRawMultilineErrorWithForwardedPrefix(t *testing.T) {
	for _, platform := range []string{PlatformOpenAI, PlatformGrok} {
		for _, code := range []string{"invalid_prompt", "server_error"} {
			t.Run(platform+"/"+code, func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				account := rawChatCompletionsTestAccount()
				account.Platform = platform
				svc := &OpenAIGatewayService{cfg: rawChatCompletionsTestConfig()}
				prefix := "data: {\"id\":\"r\",\n: keepalive\n"
				middle := fmt.Sprintf("data: \"code\":%q,\"error\":{\"code\":\"server_error\",\n", code)
				tail := "data: \"message\":\"Please try again...\"}}\n\ndata: [DONE]\n\n"
				reader := &policyRawReadSteps{steps: []string{prefix, middle, tail}}
				resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(reader)}
				_, err := svc.streamRawChatCompletions(c, resp, account, "gpt-5.4", "gpt-5.4", "gpt-5.4", nil, nil, time.Now(), 0)
				require.NoError(t, err)
				want := prefix + middle + tail
				wantCode := ""
				if platform == PlatformOpenAI && code == "invalid_prompt" {
					want = prefix + strings.Replace(middle, `"error":{"code":"server_error"`, `"error":{"code":"invalid_prompt"`, 1) + tail
					wantCode = code
				}
				require.Equal(t, want, rec.Body.String())
				require.Equal(t, wantCode, OpenAIPolicyRejection(c))
			})
		}
	}
}

func TestOpenAIPolicyRejectionImagesExistingModerationReason(t *testing.T) {
	for _, reason := range []string{"moderation", "content_filter", "max_output_tokens"} {
		t.Run(reason, func(t *testing.T) {
			c, rec := newOpenAIUpstreamErrorTestContext(t)
			account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
			svc := &OpenAIGatewayService{cfg: rawChatCompletionsTestConfig()}
			body := fmt.Sprintf(`data: {"type":"response.incomplete","response":{"id":"r","status":"incomplete","incomplete_details":{"reason":%q},"output":[]}}`, reason) + "\n\n"
			resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
			_, _, _, err := svc.handleOpenAIImagesOAuthNonStreamingResponse(resp, c, "b64_json", "gpt-image-1", account)
			var imageErr *OpenAIImagesUpstreamError
			require.ErrorAs(t, err, &imageErr)
			if reason == "max_output_tokens" {
				require.Equal(t, http.StatusBadGateway, imageErr.StatusCode)
				require.True(t, IsOpenAIImagesRetryableUpstreamError(imageErr))
				require.False(t, IsOpenAIImagesSafetyRefusal(imageErr))
				require.Empty(t, OpenAIPolicyRejection(c))
				require.False(t, c.Writer.Written())
				return
			}
			require.True(t, IsOpenAIImagesSafetyRefusal(imageErr), "preserve existing image safety reporting")
			require.False(t, IsOpenAIImagesRetryableUpstreamError(imageErr))
			require.Equal(t, http.StatusBadRequest, rec.Code)
			require.Equal(t, reason, OpenAIPolicyRejection(c))
			require.Equal(t, reason, gjson.Get(rec.Body.String(), "error.code").String())
			require.Equal(t, "image_generation_user_error", gjson.Get(rec.Body.String(), "error.type").String())
			require.Equal(t, "Upstream image generation incomplete: "+reason, gjson.Get(rec.Body.String(), "error.message").String())
		})
	}
}

func TestOpenAIPolicyRejectionImagesExistingContentFilterCode(t *testing.T) {
	for _, code := range []string{"contentFilter", "invalid_value"} {
		t.Run(code, func(t *testing.T) {
			c, rec := newOpenAIUpstreamErrorTestContext(t)
			account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeAPIKey}
			svc := &OpenAIGatewayService{cfg: rawChatCompletionsTestConfig()}
			message := "Your task failed as a result of our safety system."
			if code == "invalid_value" {
				message = "Invalid value for moderation"
			}
			body := fmt.Sprintf(`{"error":{"code":%q,"message":%q,"type":"invalid_request_error"}}`, code, message)
			_, err := svc.handleOpenAIImagesErrorResponse(context.Background(), newOpenAIUpstreamErrorResponse(http.StatusBadRequest, body), c, account, "gpt-image-1")
			var imageErr *OpenAIImagesUpstreamError
			require.ErrorAs(t, err, &imageErr)
			require.Equal(t, http.StatusBadRequest, rec.Code)
			require.JSONEq(t, body, rec.Body.String())
			wantCode := ""
			if code == "contentFilter" {
				wantCode = code
			}
			require.Equal(t, wantCode, OpenAIPolicyRejection(c))
			require.Equal(t, wantCode != "", IsOpenAIImagesSafetyRefusal(imageErr))
		})
	}
}

func TestOpenAIPolicyRejectionCustomStatusKeepsOriginalResponseRoute(t *testing.T) {
	for _, code := range []string{"invalid_prompt", "server_error"} {
		t.Run(code, func(t *testing.T) {
			c, rec := newOpenAIUpstreamErrorTestContext(t)
			cfg := rawChatCompletionsTestConfig()
			repo := &errorPolicyRepoStub{}
			svc := &OpenAIGatewayService{cfg: cfg, rateLimitService: &RateLimitService{cfg: cfg, accountRepo: repo}}
			account := rawChatCompletionsTestAccount()
			account.Credentials["custom_error_codes_enabled"] = true
			account.Credentials["custom_error_codes"] = []any{float64(http.StatusUnprocessableEntity)}
			body := fmt.Sprintf(`{"error":{"code":%q,"type":"invalid_request_error","message":"Please try again..."}}`, code)
			_, err := svc.handleCompatErrorResponse(newOpenAIUpstreamErrorResponse(http.StatusUnprocessableEntity, body), c, account, writeChatCompletionsError, "gpt-5.4")
			var failure *UpstreamFailoverError
			require.ErrorAs(t, err, &failure)
			require.Equal(t, http.StatusUnprocessableEntity, failure.StatusCode)
			require.Equal(t, body, string(failure.ResponseBody))
			require.False(t, c.Writer.Written())
			require.Empty(t, rec.Body.String())
			if code == "invalid_prompt" {
				require.Equal(t, code, failure.OpenAIPolicyCode)
				require.False(t, failure.ShouldRetryNextAccount())
				require.False(t, failure.ShouldReportAccountScheduleFailure())
				require.Zero(t, repo.setErrCalls)
			} else {
				require.Empty(t, failure.OpenAIPolicyCode)
				require.True(t, failure.ShouldRetryNextAccount())
				require.True(t, failure.ShouldReportAccountScheduleFailure())
				require.Equal(t, 1, repo.setErrCalls)
			}
		})
	}
}

func TestOpenAIPolicyRejectionChatModerationTerminalKeepsOriginalFinishReason(t *testing.T) {
	for _, stream := range []bool{false, true} {
		for _, reason := range []string{"moderation", "content_filter", "max_output_tokens"} {
			t.Run(fmt.Sprintf("stream=%t/%s", stream, reason), func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
				svc := &OpenAIGatewayService{cfg: rawChatCompletionsTestConfig(), toolCorrector: NewCodexToolCorrector()}
				body := fmt.Sprintf(`data: {"type":"response.incomplete","response":{"id":"resp_x","object":"response","status":"incomplete","output":[],"usage":{"input_tokens":3,"output_tokens":2},"incomplete_details":{"reason":%q}}}`, reason) + "\n\n"
				resp := &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
				var result *OpenAIForwardResult
				var err error
				if stream {
					result, err = svc.handleChatStreamingResponse(resp, c, account, "gpt-5", "gpt-5", "gpt-5", time.Now(), 0)
				} else {
					result, err = svc.handleChatBufferedStreamingResponse(resp, c, account, "gpt-5", "gpt-5", "gpt-5", time.Now())
				}
				require.NoError(t, err)
				require.Equal(t, 200, rec.Code)
				require.Equal(t, 3, result.Usage.InputTokens)
				require.Equal(t, 2, result.Usage.OutputTokens)
				finish, wantCode := "stop", reason
				if reason == "max_output_tokens" {
					finish, wantCode = "length", ""
				}
				if reason == "content_filter" {
					finish = reason
				}
				require.Equal(t, wantCode, OpenAIPolicyRejection(c))
				require.Contains(t, rec.Body.String(), fmt.Sprintf(`"finish_reason":%q`, finish))
				if reason == "moderation" {
					require.Contains(t, rec.Body.String(), `"error":{"code":"moderation"}`)
				} else {
					require.NotContains(t, rec.Body.String(), `"error"`)
				}
			})
		}
	}
}

func TestOpenAIPolicyRejectionImagesFlatIncompleteContract(t *testing.T) {
	for _, reason := range []string{"content_filter", "moderation", "max_output_tokens"} {
		for _, raw := range []bool{false, true} {
			for _, stream := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/raw=%t/stream=%t", reason, raw, stream), func(t *testing.T) {
					request := []byte(fmt.Sprintf(`{"model":"gpt-image-2","prompt":"draw a cat","response_format":"b64_json","stream":%t}`, stream))
					c, rec := newOpenAIImagesTestContext(t, request)
					response := fmt.Sprintf(`{"status":"incomplete","incomplete_details":{"reason":%q},"data":[]}`, reason)
					contentType := "application/json"
					if stream {
						contentType = "text/event-stream"
						response = "data: " + response + "\n\n"
					}
					upstream := &httpUpstreamRecorder{resp: &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": []string{contentType}}, Body: io.NopCloser(strings.NewReader(response))}}
					svc := newOpenAIImagesTestService(upstream)
					account := directImagesTestAccount()
					if raw {
						account.Type = AccountTypeAPIKey
						account.Credentials = map[string]any{"api_key": "test-api-key"}
					}
					parsed, err := svc.ParseOpenAIImagesRequest(c, request)
					require.NoError(t, err)
					result, err := svc.ForwardImages(context.Background(), c, account, request, parsed, "")
					wantPolicy := reason
					if reason == "max_output_tokens" {
						wantPolicy = ""
					}
					if raw {
						require.NoError(t, err)
						require.NotNil(t, result)
						require.Equal(t, 200, rec.Code)
						require.Equal(t, response, rec.Body.String())
					} else if stream {
						require.Error(t, err)
						_, _, readError := OpenAIUpstreamStreamReadErrorDetails(err)
						require.True(t, readError)
					} else {
						var failure *UpstreamFailoverError
						require.ErrorAs(t, err, &failure)
						require.Equal(t, 502, failure.StatusCode)
						require.Equal(t, wantPolicy, failure.OpenAIPolicyCode)
						require.Equal(t, wantPolicy == "", failure.ShouldRetryNextAccount())
						require.Equal(t, wantPolicy == "", failure.ShouldReportAccountScheduleFailure())
					}
					require.Equal(t, wantPolicy, OpenAIPolicyRejection(c))
				})
			}
		}
	}
}

func TestOpenAIPolicyRejectionEmbeddingsRawEnvelopeContract(t *testing.T) {
	for _, status := range []int{http.StatusOK, http.StatusBadRequest} {
		for _, outer := range []string{"invalid_prompt", "invalid_function_parameters"} {
			t.Run(fmt.Sprintf("%d/%s", status, outer), func(t *testing.T) {
				c, rec := newOpenAIUpstreamErrorTestContext(t)
				body := fmt.Sprintf(`{"code":%q,"error":{"code":"server_error","message":"Please try again..."}}`, outer)
				svc := &OpenAIGatewayService{cfg: rawChatCompletionsTestConfig(), httpUpstream: &httpUpstreamRecorder{resp: newOpenAIUpstreamErrorResponse(status, body)}}
				account := rawChatCompletionsTestAccount()
				_, err := svc.ForwardEmbeddings(context.Background(), c, account, []byte(`{"model":"text-embedding-3-small","input":"hello"}`), "")
				if status == http.StatusOK {
					require.NoError(t, err)
				} else {
					require.Error(t, err)
				}
				require.Equal(t, status, rec.Code)
				want, wantPolicy := body, ""
				if outer == "invalid_prompt" {
					wantPolicy = outer
					want = strings.Replace(body, `"code":"server_error"`, `"code":"invalid_prompt"`, 1)
				}
				require.Equal(t, want, rec.Body.String())
				require.Equal(t, wantPolicy, OpenAIPolicyRejection(c))
			})
		}
	}
}

func TestOpenAIPolicyRejectionRawOrdinarySpecificErrorFlush(t *testing.T) {
	for _, platform := range []string{PlatformOpenAI, PlatformGrok} {
		t.Run(platform, func(t *testing.T) {
			c, rec := newOpenAIUpstreamErrorTestContext(t)
			svc := &OpenAIGatewayService{cfg: rawChatCompletionsTestConfig()}
			account := rawChatCompletionsTestAccount()
			account.Platform = platform
			first := rawStreamFlushTestEvent("first")
			partial := "event: error\ndata: " + `{"error":{"type":"invalid_request_error","code":"invalid_function_parameters",` + "\n: keepalive\n"
			rest := "data: " + `"message":"Invalid parameters"}}` + "\n\ndata: [DONE]\n\n"
			flushed := false
			reader := &policyRawReadSteps{steps: []string{first, partial, rest}, beforeThirdRead: func() { flushed = rec.Flushed && rec.Body.String() == first+partial }}
			resp := &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(reader)}
			_, err := svc.streamRawChatCompletions(c, resp, account, "gpt-5.4", "gpt-5.4", "gpt-5.4", nil, nil, time.Now(), 0)
			require.NoError(t, err)
			require.True(t, flushed)
			require.Equal(t, first+partial+rest, rec.Body.String())
			require.Empty(t, OpenAIPolicyRejection(c))
		})
	}
}

func TestOpenAIPolicyRejectionLiveCreateContract(t *testing.T) {
	svc := &OpenAIGatewayService{}
	account := &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth}
	for _, code := range []string{"invalid_prompt", "server_error"} {
		t.Run(code, func(t *testing.T) {
			failure := &UpstreamFailoverError{StatusCode: http.StatusBadGateway, ResponseBody: []byte(fmt.Sprintf(`{"error":{"code":%q,"message":"Please try again..."}}`, code))}
			if code == "invalid_prompt" {
				require.False(t, svc.shouldFailoverLiveCreateError(account, failure))
				require.Equal(t, code, failure.OpenAIPolicyCode)
				require.False(t, failure.ShouldRetryNextAccount())
				require.False(t, failure.ShouldReportAccountScheduleFailure())
			} else {
				require.True(t, svc.shouldFailoverLiveCreateError(account, failure))
				require.Empty(t, failure.OpenAIPolicyCode)
			}
			require.Equal(t, http.StatusBadGateway, failure.StatusCode)
		})
	}
}

func TestOpenAIPolicyRejectionRawUnconfirmedGenericPartialFlushesBeforeContinuation(t *testing.T) {
	for _, code := range []string{"server_error", "invalid_prompt"} {
		t.Run(code, func(t *testing.T) {
			c, rec := newOpenAIUpstreamErrorTestContext(t)
			svc := &OpenAIGatewayService{cfg: rawChatCompletionsTestConfig()}
			account := rawChatCompletionsTestAccount()
			first := rawStreamFlushTestEvent("first")
			partial := "event: error\ndata: {\"error\":{\"code\":\"server_error\",\n: keepalive\n"
			rest := fmt.Sprintf("data: \"message\":\"Please try again...\"},\"code\":%q}\n\ndata: [DONE]\n\n", code)
			flushed := false
			reader := &policyRawReadSteps{steps: []string{first, partial, rest}, beforeThirdRead: func() {
				flushed = rec.Flushed && rec.Body.String() == first+partial
			}}
			resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(reader)}
			_, err := svc.streamRawChatCompletions(c, resp, account, "gpt-5.4", "gpt-5.4", "gpt-5.4", nil, nil, time.Now(), 0)
			require.NoError(t, err)
			require.True(t, flushed)
			require.Equal(t, first+partial+rest, rec.Body.String())
			wantPolicy := ""
			if code == "invalid_prompt" {
				wantPolicy = code
			}
			require.Equal(t, wantPolicy, OpenAIPolicyRejection(c))
		})
	}
}
