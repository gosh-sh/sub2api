package service

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/gin-gonic/gin"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"
)

const openAIPolicyRejectionKey = "openai_policy_rejection_code"

// Policy decisions rely on structured provider codes, never on message text.
func openAIPolicyRejectionCode(account *Account, payload []byte) string {
	if account == nil || account.Platform != PlatformOpenAI {
		return ""
	}
	return OpenAIPolicyCodeFromPayload(payload)
}

// OpenAIPolicyCodeFromPayload inspects a response known to come from OpenAI.
func OpenAIPolicyCodeFromPayload(payload []byte) string {
	if !gjson.ValidBytes(payload) {
		return ""
	}
	// When a response has its own explicit terminal error, it takes
	// precedence over the outer wrapper and any earlier event.
	responseCode := gjson.GetBytes(payload, "response.error.code").String()
	if !isGenericOpenAIErrorCode(responseCode) {
		return recognizedOpenAIPolicyCode(responseCode)
	}
	for _, code := range []string{
		extractUpstreamErrorCode(payload),
		gjson.GetBytes(payload, "code").String(),
	} {
		if code := recognizedOpenAIPolicyCode(code); code != "" {
			return code
		}
	}
	if gjson.GetBytes(payload, "type").String() == "response.incomplete" {
		if code := recognizedOpenAIIncompletePolicyReason(gjson.GetBytes(payload, "response.incomplete_details.reason").String()); code != "" {
			return code
		}
	}
	if gjson.GetBytes(payload, "status").String() == "incomplete" {
		return recognizedOpenAIIncompletePolicyReason(gjson.GetBytes(payload, "incomplete_details.reason").String())
	}
	return ""
}

func recognizedOpenAIPolicyCode(code string) string {
	code = strings.TrimSpace(code)
	if strings.EqualFold(code, "cyber_policy") || strings.EqualFold(code, "contentFilter") {
		return code
	}
	switch code {
	case "invalid_prompt", "bio_policy", "content_policy_violation",
		"image_content_policy_violation", "misalignment_policy_violation", "moderation_blocked", "content_filter":
		return code
	default:
		return ""
	}
}

// These exact incomplete reasons already denote content moderation in the
// Images adapter. Keep the provider's reason as the machine-readable code.
func recognizedOpenAIIncompletePolicyReason(reason string) string {
	reason = strings.TrimSpace(reason)
	switch reason {
	case "content_filter", "moderation":
		return reason
	default:
		return ""
	}
}

func openAIHasStructuredError(payload []byte) bool {
	eventType := gjson.GetBytes(payload, "type").String()
	return eventType == "error" || eventType == "response.failed" ||
		gjson.GetBytes(payload, "error").IsObject() || gjson.GetBytes(payload, "response.error").IsObject()
}

func openAIHasStructuredFailure(payload []byte) bool {
	return openAIHasStructuredError(payload) || gjson.GetBytes(payload, "status").String() == "incomplete" ||
		(gjson.GetBytes(payload, "code").Type == gjson.String && gjson.GetBytes(payload, "message").Type == gjson.String)
}

func markOpenAIPolicyRejection(c *gin.Context, account *Account, payload []byte) {
	if code := openAIPolicyRejectionCode(account, payload); code != "" && c != nil {
		c.Set(openAIPolicyRejectionKey, code)
	}
}

func OpenAIPolicyRejection(c *gin.Context) string {
	if c == nil {
		return ""
	}
	return c.GetString(openAIPolicyRejectionKey)
}

func ClearOpenAIPolicyRejection(c *gin.Context) {
	if c != nil {
		c.Set(openAIPolicyRejectionKey, "")
	}
}

// StopOpenAIPolicyFailover also covers legacy failover constructors and a
// transport error following an already observed policy rejection.
func StopOpenAIPolicyFailover(c *gin.Context, account *Account, err *UpstreamFailoverError) {
	if account == nil || account.Platform != PlatformOpenAI || err == nil {
		return
	}
	code := err.OpenAIPolicyCode
	if code == "" {
		code = openAIPolicyRejectionCode(account, err.ResponseBody)
	}
	if code == "" {
		code = OpenAIPolicyRejection(c)
	}
	if code != "" {
		err.stopForOpenAIPolicy(code)
		SetOpenAIPolicyFailoverCode(c, err)
	}
}

func (e *UpstreamFailoverError) stopForOpenAIPolicy(code string) {
	e.OpenAIPolicyCode = code
	e.NextAccountAction = NextAccountStop
	e.Scope = GatewayFailureScopeRequest
	e.RetryableOnSameAccount = false
}

func SetOpenAIPolicyFailoverCode(c *gin.Context, err *UpstreamFailoverError) {
	if c != nil && err != nil && err.OpenAIPolicyCode != "" {
		c.Set(openAIPolicyRejectionKey, err.OpenAIPolicyCode)
	}
}

// OpenAIErrorObject adds the provider code to the existing client envelope.
func OpenAIErrorObject(c *gin.Context, errType, message string) gin.H {
	errorObject := gin.H{"type": errType, "message": message}
	if code := OpenAIPolicyRejection(c); code != "" {
		errorObject["code"] = code
	}
	return errorObject
}

// openAIPolicyClientErrorCode preserves specific upstream codes and supplies
// the observed policy code when a generic wrapper would otherwise hide it.
func openAIPolicyClientErrorCode(c *gin.Context, code string) string {
	if policyCode := OpenAIPolicyRejection(c); policyCode != "" && isGenericOpenAIErrorCode(code) {
		return policyCode
	}
	return code
}

// patchOpenAIClientPolicyPayload adds the actual code to an existing error
// object. Flat provider errors already carry a machine-readable code and
// specific error codes retain their original meaning.
func patchOpenAIClientPolicyPayload(payload []byte, policyCode string) ([]byte, bool) {
	if policyCode == "" {
		return payload, false
	}
	changed := false
	for _, path := range []string{"error", "response.error"} {
		if !gjson.GetBytes(payload, path).IsObject() || !isGenericOpenAIErrorCode(gjson.GetBytes(payload, path+".code").String()) {
			continue
		}
		if patched, err := sjson.SetBytes(payload, path+".code", policyCode); err == nil {
			payload = patched
			changed = true
		}
	}
	return payload, changed
}

// policyClientFrameCode preserves the observed policy code in an existing
// error frame, including a generic terminal frame paired with a bare error.
// The upstream frame is classified before this client-only change.
func policyClientFrameCode(c *gin.Context, account *Account, payload []byte, eventType string) ([]byte, bool) {
	if account == nil || account.Platform != PlatformOpenAI || !gjson.ValidBytes(payload) {
		return payload, false
	}
	switch eventType {
	case "error":
		return patchOpenAIClientPolicyPayload(payload, openAIPolicyRejectionCode(account, payload))
	case "response.incomplete", "response.cancelled", "response.canceled", "response.completed", "response.done":
		return patchOpenAIClientPolicyPayload(payload, openAISelectedTerminalPolicyCode("", payload, eventType))
	case "response.failed":
	default:
		return payload, false
	}
	code := OpenAIPolicyRejection(c)
	if code == "" {
		return payload, false
	}
	if isGenericOpenAIErrorCode(gjson.GetBytes(payload, "response.error.code").String()) {
		patched, err := sjson.SetBytes(payload, "response.error.code", code)
		if err == nil {
			return patched, true
		}
	}
	return payload, false
}

// A bare error is already being converted to a terminal event by the original
// transport. Supply the actual provider code to that existing conversion.
func policyBareErrorSource(c *gin.Context, account *Account, payload []byte) []byte {
	if account == nil || account.Platform != PlatformOpenAI {
		return payload
	}
	code := OpenAIPolicyRejection(c)
	if code == "" || gjson.GetBytes(payload, "error.code").String() == code {
		return payload
	}
	if patched, err := sjson.SetBytes(payload, "error.code", code); err == nil {
		return patched
	}
	return payload
}

// observeOpenAIPolicyEvent tracks the provider's error signal for the current
// attempt. A specific error in the authoritative failed frame supersedes a
// preceding bare error; a generic wrapper can still carry that earlier code.
func observeOpenAIPolicyEvent(c *gin.Context, account *Account, payload []byte, eventType string) {
	if c == nil || account == nil || account.Platform != PlatformOpenAI {
		return
	}
	previous := OpenAIPolicyRejection(c)
	if code := openAIEventPolicyCode(previous, payload, eventType, false); code != previous {
		c.Set(openAIPolicyRejectionKey, code)
	}
}

// A generic nested wrapper must not hide a specific code in the outer error.
func openAISpecificUpstreamErrorCode(payload []byte) string {
	for _, code := range []string{
		gjson.GetBytes(payload, "response.error.code").String(),
		extractUpstreamErrorCode(payload),
		gjson.GetBytes(payload, "code").String(),
	} {
		if !isGenericOpenAIErrorCode(code) {
			return code
		}
	}
	return ""
}

// A selected terminal may supersede a provisional error. Keep this decision
// separate from whether the legacy transport accepts that terminal.
func openAISelectedTerminalPolicyCode(previous string, payload []byte, eventType string) string {
	return openAIEventPolicyCode(previous, payload, eventType, true)
}

func openAIEventPolicyCode(previous string, payload []byte, eventType string, selected bool) string {
	if !gjson.ValidBytes(payload) {
		return previous
	}
	if selected {
		if eventType == "response.completed" || eventType == "response.done" {
			switch strings.TrimSpace(gjson.GetBytes(payload, "response.status").String()) {
			case "", "completed":
				return ""
			case "incomplete":
				eventType = "response.incomplete"
			case "cancelled", "canceled":
				eventType = "response.cancelled"
			case "failed":
				eventType = "response.failed"
			default:
				return previous
			}
		}
		switch eventType {
		case "response.failed", "response.cancelled", "response.canceled", "response.incomplete":
		default:
			return previous
		}
	}
	if code := OpenAIPolicyCodeFromPayload(payload); code != "" {
		return code
	}
	switch eventType {
	case "response.failed", "error":
		if openAISpecificUpstreamErrorCode(payload) != "" {
			return ""
		}
	case "response.cancelled", "response.canceled":
		if selected {
			return ""
		}
	case "response.incomplete":
		reason := gjson.GetBytes(payload, "response.incomplete_details.reason")
		if !reason.Exists() && gjson.GetBytes(payload, "status").String() == "incomplete" {
			reason = gjson.GetBytes(payload, "incomplete_details.reason")
		}
		if reason.Type == gjson.String && reason.Str != "" {
			if code := recognizedOpenAIIncompletePolicyReason(reason.Str); code != "" || selected {
				return code
			}
		}
	}
	return previous
}

func openAICompatPolicyPayload(c *gin.Context, account *Account, frame openAICompatSSEFrame) string {
	payload := openAICompatPayloadWithEventType(frame.Data, frame.EventType)
	eventType := effectiveOpenAISSEEventType([]byte(payload), frame.EventType)
	if frame.EventType == "error" || frame.EventType == "response.incomplete" {
		observeOpenAIPolicyEvent(c, account, []byte(payload), frame.EventType)
	}
	if eventType == "error" || eventType == "response.failed" || eventType == "response.incomplete" {
		observeOpenAIPolicyEvent(c, account, []byte(payload), eventType)
	}
	return payload
}

func reconcileOpenAISelectedTerminal(c *gin.Context, account *Account, payload []byte, eventType string) {
	if c == nil || account == nil || account.Platform != PlatformOpenAI {
		return
	}
	previous := OpenAIPolicyRejection(c)
	if code := openAISelectedTerminalPolicyCode(previous, payload, strings.TrimSpace(eventType)); code != previous {
		c.Set(openAIPolicyRejectionKey, code)
	}
}

// Add the recognized provider code to an already converted client payload.
// Keep the original value untouched when no policy code is present.
func openAIPolicyPayloadWithCode(response any, code, codePath string) any {
	if code == "" {
		return response
	}
	payload, err := json.Marshal(response)
	if err != nil {
		return response
	}
	patched, err := sjson.SetBytes(payload, codePath, code)
	if err != nil {
		return response
	}
	return json.RawMessage(patched)
}

func openAIPolicyEventToSSE(eventType string, event any, code, codePath string) (string, error) {
	data, err := json.Marshal(openAIPolicyPayloadWithCode(event, code, codePath))
	if err != nil {
		return "", err
	}
	if eventType == "" {
		return fmt.Sprintf("data: %s\n\n", data), nil
	}
	return fmt.Sprintf("event: %s\ndata: %s\n\n", eventType, data), nil
}

// observeOpenAIChatPolicyOutcome handles both Chat Completions error objects and
// the explicit content_filter finish reason, before any protocol conversion.
// A filtered choice remains a policy refusal even if other choices then finish.
func observeOpenAIChatPolicyOutcome(c *gin.Context, account *Account, payload []byte, eventName string, filtered bool) bool {
	if c == nil || account == nil || account.Platform != PlatformOpenAI {
		return filtered
	}

	eventType := gjson.GetBytes(payload, "type").String()
	if eventName == "response.incomplete" || eventType == "response.incomplete" {
		observeOpenAIPolicyEvent(c, account, payload, "response.incomplete")
	}
	isError := eventName == "error" || eventName == "response.failed" || openAIHasStructuredFailure(payload)
	if isError {
		observeOpenAIPolicyEvent(c, account, payload, "error")
	}

	choices := gjson.GetBytes(payload, "choices")
	if !choices.IsArray() {
		return filtered
	}
	finished := false
	for _, choice := range choices.Array() {
		reason := choice.Get("finish_reason")
		if reason.Type != gjson.String || reason.Str == "" {
			continue
		}
		if reason.Str == "content_filter" && gjson.ValidBytes(payload) {
			if OpenAIPolicyRejection(c) == "" {
				c.Set(openAIPolicyRejectionKey, reason.Str)
			}
			return true
		}
		finished = true
	}
	// A genuine ordinary terminal choice supersedes a provisional bare error;
	// an already filtered choice is itself an authoritative terminal outcome.
	if finished && !isError && !filtered && OpenAIPolicyRejection(c) != "" && gjson.ValidBytes(payload) {
		ClearOpenAIPolicyRejection(c)
	}
	return filtered
}

func isGenericOpenAIErrorCode(code string) bool {
	switch strings.TrimSpace(code) {
	case "", "server_error", "upstream_error", "internal_error":
		return true
	default:
		return false
	}
}
