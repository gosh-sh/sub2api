package service

import (
	"context"
	"net/http"
	"testing"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func TestOpenAIPolicyRejectionStructuredCode(t *testing.T) {
	account := &Account{Platform: PlatformOpenAI}
	tests := []struct{ body, code string }{
		{`{"error":{"code":"invalid_prompt","message":"Please try again..."}}`, "invalid_prompt"},
		{`{"response":{"error":{"code":"bio_policy"}}}`, "bio_policy"},
		{`{"type":"response.failed","code":"bio_policy","response":{"error":{"code":"rate_limit_exceeded"}}}`, ""},
		{`{"type":"response.failed","error":{"code":"server_error"},"response":{"error":{"code":"bio_policy"}}}`, "bio_policy"},
		{`{"type":"response.failed","code":"bio_policy","response":{"error":{"code":"server_error"}}}`, "bio_policy"},
		{`{"type":"error","code":"cyber_policy"}`, "cyber_policy"},
		{`{"error":{"code":"content_policy_violation"}}`, "content_policy_violation"},
		{`{"error":{"code":"misalignment_policy_violation"}}`, "misalignment_policy_violation"},
		{`{"error":{"code":"image_content_policy_violation"}}`, "image_content_policy_violation"},
		{`{"error":{"code":"moderation_blocked"}}`, "moderation_blocked"},
		{`{"error":{"code":"contentFilter"}}`, "contentFilter"},
		{`{"error":{"code":"invalid_value","message":"Invalid moderation setting"}}`, ""},
		{`{"type":"response.incomplete","response":{"incomplete_details":{"reason":"moderation"}}}`, "moderation"},
		{`{"status":"incomplete","incomplete_details":{"reason":"moderation"}}`, "moderation"},
		{`{"error":{"code":"moderation"}}`, ""},
		{`{"type":"response.incomplete","response":{"incomplete_details":{"reason":"content_filter"}}}`, "content_filter"},
		{`{"error":{"message":"This mentions invalid_prompt and cyber_policy"}}`, ""},
		{`{"error":{"code":"server_error","message":"Please try again..."}}`, ""},
		{`{"error":{"code":"model_not_found"}}`, ""},
	}
	for _, tt := range tests {
		t.Run(tt.body, func(t *testing.T) {
			require.Equal(t, tt.code, openAIPolicyRejectionCode(account, []byte(tt.body)))
			require.Empty(t, openAIPolicyRejectionCode(&Account{Platform: PlatformGrok}, []byte(tt.body)))
		})
	}
}

func TestOpenAIPolicyRejectionStopsHTTPFailoverWithoutChangingStatus(t *testing.T) {
	svc := &OpenAIGatewayService{cfg: &config.Config{}}
	account := newOpenAIUpstreamErrorTestAccount()
	body := []byte(`{"error":{"code":"invalid_prompt","message":"Please try again..."}}`)
	c, _ := newOpenAIUpstreamErrorTestContext(t)
	resp := newOpenAIUpstreamErrorResponse(http.StatusBadGateway, string(body))
	err := svc.failoverOpenAIUpstreamHTTPError(context.Background(), c, account, resp, body, "Please try again...", "gpt-5.4")
	require.NotNil(t, err)
	require.Equal(t, http.StatusBadGateway, err.StatusCode)
	require.Equal(t, body, err.ResponseBody)
	require.Equal(t, "invalid_prompt", err.OpenAIPolicyCode)
	require.False(t, err.ShouldRetryNextAccount())
	require.False(t, err.ShouldReportAccountScheduleFailure())
	require.False(t, err.RetryableOnSameAccount)
	_, _, eligible := classifyOpenAIAPIKeyHealthFailure(err)
	require.False(t, eligible)

	ordinary := svc.newOpenAIAccountFailoverError(account, http.StatusBadGateway, nil, []byte(`{"error":{"code":"server_error"}}`), "", false, true)
	require.True(t, ordinary.ShouldRetryNextAccount())
	require.True(t, ordinary.ShouldReportAccountScheduleFailure())
	grok := svc.newOpenAIAccountFailoverError(&Account{Platform: PlatformGrok}, http.StatusBadGateway, nil, body, "", false, true)
	require.True(t, grok.ShouldRetryNextAccount())
	require.True(t, grok.ShouldReportAccountScheduleFailure())
}

func TestOpenAIPolicyRejectionDirect400PreservesExistingEnvelope(t *testing.T) {
	c, rec := newOpenAIUpstreamErrorTestContext(t)
	svc := &OpenAIGatewayService{cfg: &config.Config{}}
	account := newOpenAIUpstreamErrorTestAccount()
	resp := newOpenAIUpstreamErrorResponse(http.StatusBadRequest, `{"error":{"code":"content_policy_violation","message":"Rejected"}}`)
	_, err := svc.handleCompatErrorResponse(resp, c, account, writeChatCompletionsError)
	require.Error(t, err)
	require.Equal(t, http.StatusBadRequest, rec.Code)
	require.Equal(t, "content_policy_violation", gjson.Get(rec.Body.String(), "error.code").String())
	require.Equal(t, "invalid_request_error", gjson.Get(rec.Body.String(), "error.type").String())
	require.Equal(t, "Rejected", gjson.Get(rec.Body.String(), "error.message").String())
	require.Equal(t, "content_policy_violation", OpenAIPolicyRejection(c))
	ClearOpenAIPolicyRejection(c)
	require.Empty(t, OpenAIPolicyRejection(c))
}

func TestOpenAIPolicyRejectionSchedulerRatingNeutral(t *testing.T) {
	resetOpenAIAdvancedSchedulerSettingCacheForTest()
	t.Cleanup(resetOpenAIAdvancedSchedulerSettingCacheForTest)
	account := &Account{ID: 9101, Platform: PlatformOpenAI}
	svc := &OpenAIGatewayService{
		cfg:                &config.Config{},
		rateLimitService:   newOpenAIAdvancedSchedulerRateLimitService("true"),
		openaiAccountStats: newOpenAIAccountRuntimeStats(),
	}
	ttft := 100
	svc.ReportOpenAIAccountScheduleResult(account, "gpt-5.4", true, &ttft)
	before, _, _ := svc.openaiAccountStats.snapshot(account.ID)
	require.Zero(t, before)

	policy := svc.newOpenAIAccountFailoverError(account, http.StatusBadGateway, nil,
		[]byte(`{"error":{"code":"bio_policy"}}`), "", false, false)
	svc.ReportOpenAIAccountScheduleResult(account, "gpt-5.4", false, nil, policy)
	afterPolicy, _, _ := svc.openaiAccountStats.snapshot(account.ID)
	require.Equal(t, before, afterPolicy)

	ordinary := svc.newOpenAIAccountFailoverError(account, http.StatusBadGateway, nil,
		[]byte(`{"error":{"code":"server_error"}}`), "", false, false)
	svc.ReportOpenAIAccountScheduleResult(account, "gpt-5.4", false, nil, ordinary)
	afterFailure, _, _ := svc.openaiAccountStats.snapshot(account.ID)
	require.Greater(t, afterFailure, afterPolicy)
}

func TestOpenAIPolicyRejectionBareErrorUsesObservedCodeInExistingFailedFrame(t *testing.T) {
	c, _ := newOpenAIUpstreamErrorTestContext(t)
	account := newOpenAIUpstreamErrorTestAccount()
	source := []byte(`{"type":"error","code":"invalid_prompt","error":{"code":"server_error","message":"Blocked"}}`)
	observeOpenAIPolicyEvent(c, account, source, "error")
	require.Equal(t, "invalid_prompt", OpenAIPolicyRejection(c))
	patched := policyBareErrorSource(c, account, source)
	require.Equal(t, "invalid_prompt", gjson.GetBytes(patched, "error.code").String())
	require.Equal(t, "Blocked", gjson.GetBytes(patched, "error.message").String())
}
