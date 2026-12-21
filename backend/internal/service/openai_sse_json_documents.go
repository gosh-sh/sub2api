package service

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"slices"
	"strings"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/tidwall/gjson"
)

const (
	maxOpenAIConcatenatedJSONDocuments = 16
	maxOpenAIConcatenatedJSONBytes     = 16 * 1024 * 1024
)

// splitOpenAIConcatenatedJSONDocuments recognizes the narrow corruption shape
// produced when multiple complete Responses events arrive in one transport
// message. Other malformed payloads are left untouched for normal error paths.
func splitOpenAIConcatenatedJSONDocuments(payload []byte) ([][]byte, bool) {
	payload = bytes.TrimSpace(payload)
	if len(payload) == 0 || len(payload) > maxOpenAIConcatenatedJSONBytes || json.Valid(payload) {
		return nil, false
	}

	decoder := json.NewDecoder(bytes.NewReader(payload))
	documents := make([][]byte, 0, 2)
	for {
		var raw json.RawMessage
		err := decoder.Decode(&raw)
		if err != nil {
			if err == io.EOF && len(documents) > 1 {
				return documents, true
			}
			return nil, false
		}
		raw = bytes.TrimSpace(raw)
		var envelope struct {
			Type string `json:"type"`
		}
		if err := json.Unmarshal(raw, &envelope); err != nil {
			return nil, false
		}
		eventType := strings.TrimSpace(envelope.Type)
		if eventType == "" || strings.ContainsAny(eventType, "\r\n") {
			return nil, false
		}
		if len(documents) == maxOpenAIConcatenatedJSONDocuments {
			return nil, false
		}
		documents = append(documents, raw)
	}
}

type openAISSEJSONDocumentScanner struct {
	scanner *bufio.Scanner
	pending []string
	current string
}

func newOpenAISSEJSONDocumentScanner(scanner *bufio.Scanner) *openAISSEJSONDocumentScanner {
	return &openAISSEJSONDocumentScanner{scanner: scanner}
}

func (s *openAISSEJSONDocumentScanner) Scan() bool {
	if len(s.pending) > 0 {
		s.current = s.pending[0]
		s.pending = s.pending[1:]
		return true
	}
	if s.scanner == nil || !s.scanner.Scan() {
		return false
	}

	line := s.scanner.Text()
	data, ok := extractOpenAISSEDataLine(line)
	if !ok {
		s.current = line
		return true
	}
	if len(data) > maxOpenAIConcatenatedJSONBytes {
		s.current = line
		return true
	}
	documents, repaired := splitOpenAIConcatenatedJSONDocuments([]byte(data))
	if !repaired {
		s.current = line
		return true
	}

	expanded := make([]string, 0, len(documents)*3)
	for i, document := range documents {
		if i > 0 {
			var envelope struct {
				Type string `json:"type"`
			}
			_ = json.Unmarshal(document, &envelope)
			expanded = append(expanded, "event: "+strings.TrimSpace(envelope.Type))
		}
		expanded = append(expanded, "data: "+string(document), "")
	}
	s.current = expanded[0]
	s.pending = expanded[1:]
	return true
}

func (s *openAISSEJSONDocumentScanner) Text() string {
	return s.current
}

func (s *openAISSEJSONDocumentScanner) Err() error {
	if s.scanner == nil {
		return nil
	}
	return s.scanner.Err()
}

// The legacy Responses readers still classify each original physical line.
// A completed multiline failure supplies an additional policy observation and
// an optional client-only rewrite of the valid assembled frame.
type openAISSEPolicyBatch struct {
	forwardedLines  []string
	ordinaryOutcome bool
	lines           []string
	payload         []byte
	eventType       string
	clientLines     []string
	clientPayload   []byte
}

func (b *openAISSEPolicyBatch) observe(c *gin.Context, account *Account, outputStarted, acceptTerminal, recoverBare bool, transform func([]byte, string) []byte) {
	if b.payload == nil && !b.ordinaryOutcome {
		return
	}
	selectedTerminal := b.eventType == "response.incomplete" || b.eventType == "response.cancelled" || b.eventType == "response.canceled" || b.eventType == "response.completed" || b.eventType == "response.done"
	if selectedTerminal {
		if recoverBare && (b.eventType == "response.completed" || b.eventType == "response.done") {
			ClearOpenAIPolicyRejection(c)
			acceptTerminal = true
		}
		if !acceptTerminal {
			return
		}
	}
	if b.ordinaryOutcome {
		// Clear a provisional policy error only for a terminal the transport
		// actually accepts, or an explicit ordinary error/response.failed.
		ClearOpenAIPolicyRejection(c)
		return
	}
	if selectedTerminal {
		reconcileOpenAISelectedTerminal(c, account, b.payload, b.eventType)
		if openAISelectedTerminalPolicyCode("", b.payload, b.eventType) == "" {
			return
		}
	} else {
		observeOpenAIPolicyEvent(c, account, b.payload, b.eventType)
		if b.eventType != "response.failed" && (b.eventType != "error" || openAIPolicyRejectionCode(account, b.payload) == "") {
			return
		}
	}
	if OpenAIPolicyRejection(c) == "" {
		return
	}
	// Never let a client rewrite of one invalid fragment corrupt the joined
	// policy event. Classify usage, status and failover using the original lines.
	clientLines := slices.Concat(b.forwardedLines, b.lines)
	patchOpenAISSELines(clientLines, func(payload []byte) ([]byte, bool) {
		original := payload
		payload, _ = sanitizeOpenAIResponseFailedEventForClient(payload, b.eventType, outputStarted)
		if selectedTerminal {
			payload, _ = patchOpenAIClientPolicyPayload(payload, OpenAIPolicyRejection(c))
		} else {
			payload, _ = policyClientFrameCode(c, account, payload, b.eventType)
		}
		if transform != nil {
			payload = transform(payload, b.eventType)
		}
		b.clientPayload = payload
		return payload, !bytes.Equal(original, payload)
	})
	// Observed fragments were already released by the legacy transport. Patch
	// the remaining SSE lines only when their original prefix still matches.
	if slices.Equal(b.forwardedLines, clientLines[:len(b.forwardedLines)]) {
		b.clientLines = clientLines[len(b.forwardedLines):]
	}
}

func (b *openAISSEPolicyBatch) clientLine(index int) *string {
	if b.clientLines == nil {
		return nil
	}
	return &b.clientLines[index]
}

type openAISSEPolicyLineBuffer struct {
	enabled          bool
	partial          openAISSEPartialJSON
	forwarded        openAISSEPartialJSON
	eventName        string
	partialStartedAt time.Time
}

func (b *openAISSEPolicyLineBuffer) add(line string) openAISSEPolicyBatch {
	if !b.enabled {
		return openAISSEPolicyBatch{lines: []string{line}}
	}
	// An event may declare its type late or carry an error category as its
	// JSON type. Observe its complete JSON while releasing each original line.
	if accepted, complete := b.forwarded.appendLine(line); accepted {
		batch := openAISSEPolicyBatch{lines: []string{line}}
		if complete {
			payload := []byte(b.forwarded.data)
			lines := b.forwarded.take()
			if eventType := openAISSEPolicyObservationType(payload, b.eventName); eventType != "" {
				batch.eventType = eventType
				batch.payload = payload
				batch.forwardedLines = lines[:len(lines)-1]
			}
		}
		return batch
	}
	if accepted, complete := b.partial.appendLine(line); accepted {
		payload := []byte(b.partial.data)
		eventType := effectiveOpenAISSEEventType(payload, b.eventName)
		if !complete && !openAISSEPartialHasOrdinaryOutcome(payload, eventType) {
			return openAISSEPolicyBatch{}
		}
		batch := b.flush()
		batch.eventType = eventType
		if complete {
			batch.payload = payload
		} else {
			batch.ordinaryOutcome = true
		}
		return batch
	}
	batch := b.flush()
	if name, ok := extractOpenAISSEEventLine(line); ok {
		b.eventName = name
	} else if line == "" {
		b.eventName = ""
	}
	if data, ok := extractOpenAISSEDataLine(line); ok {
		payload := []byte(data)
		eventType := effectiveOpenAISSEEventType(payload, b.eventName)
		switch {
		case isOpenAISSEPolicyEvent(eventType):
			if b.partial.start(line) {
				if openAISSEPartialHasOrdinaryOutcome(payload, eventType) {
					batch.lines = append(batch.lines, b.partial.take()...)
					batch.eventType = eventType
					batch.ordinaryOutcome = true
				} else {
					b.partialStartedAt = time.Now()
				}
				return batch
			}
		case !strings.HasPrefix(eventType, "response.") || isOpenAISSEPolicyEvent(b.eventName):
			// Normal Responses lifecycle events already declare their type.
			// Other payloads may be flat or named errors, including multiline JSON.
			if !b.forwarded.start(line) && gjson.ValidBytes(payload) {
				if observedType := openAISSEPolicyObservationType(payload, b.eventName); observedType != "" {
					batch.eventType = observedType
					batch.payload = payload
				}
			}
		}
	}
	batch.lines = append(batch.lines, line)
	return batch
}

func isOpenAISSEPolicyEvent(eventType string) bool {
	switch eventType {
	case "error", "response.failed", "response.incomplete", "response.cancelled", "response.canceled", "response.completed", "response.done":
		return true
	default:
		return false
	}
}

// Observe named errors and structured flat failures even when the JSON type
// describes the error category rather than the SSE event.
func openAISSEPolicyObservationType(payload []byte, eventName string) string {
	eventType := effectiveOpenAISSEEventType(payload, eventName)
	if isOpenAISSEPolicyEvent(eventType) {
		return eventType
	}
	if eventName == "error" || eventName == "response.incomplete" {
		return eventName
	}
	if openAIHasStructuredFailure(payload) {
		return "error"
	}
	return ""
}

// Release a partial event once its structured fields establish an ordinary
// outcome. Keep buffering when a continuation can still carry a policy code.
// The physical lines and all legacy routing decisions remain unchanged.
func openAISSEPartialHasOrdinaryOutcome(payload []byte, eventType string) bool {
	if eventType == "response.completed" || eventType == "response.done" {
		status := gjson.GetBytes(payload, "response.status")
		switch strings.TrimSpace(status.String()) {
		case "", "completed":
			// The selected-terminal classifier also accepts an absent status.
			// That absence is decisive only once the response value is complete.
			return status.Exists() || gjson.Valid(gjson.GetBytes(payload, "response").Raw)
		case "failed":
			eventType = "response.failed"
		case "cancelled", "canceled":
			eventType = "response.cancelled"
		case "incomplete":
			eventType = "response.incomplete"
		default:
			return false
		}
	}
	// The specific response.error.code takes precedence over wrapper codes.
	code := gjson.GetBytes(payload, "response.error.code")
	if code.Type != gjson.String || isGenericOpenAIErrorCode(code.Str) || recognizedOpenAIPolicyCode(code.Str) != "" {
		return false
	}
	switch eventType {
	case "error", "response.failed", "response.cancelled", "response.canceled":
		return true
	case "response.incomplete":
		// Moderation can also be expressed by the incomplete reason.
		reason := gjson.GetBytes(payload, "response.incomplete_details.reason")
		return reason.Type == gjson.String && reason.Str != "" && recognizedOpenAIIncompletePolicyReason(reason.Str) == ""
	default:
		return false
	}
}

func (b *openAISSEPolicyLineBuffer) flush() openAISSEPolicyBatch {
	b.forwarded.take()
	b.partialStartedAt = time.Time{}
	return openAISSEPolicyBatch{lines: b.partial.take()}
}

func (b *openAISSEPolicyLineBuffer) deadline(timeout time.Duration) time.Time {
	if b.partialStartedAt.IsZero() || timeout <= 0 {
		return time.Time{}
	}
	return b.partialStartedAt.Add(timeout)
}

// Synchronous readers can consume the same buffer without changing their
// original scanner or the transport's line-based classification.
type openAISSELineScanner interface {
	Scan() bool
	Text() string
	Err() error
}

type openAISSEPolicyDocumentScanner struct {
	openAISSELineScanner
	buffer              openAISSEPolicyLineBuffer
	batch               openAISSEPolicyBatch
	index               int
	continuationTimeout time.Duration
	reader              openAISSEContinuationReader
}

func newOpenAISSEPolicyDocumentScanner(scanner openAISSELineScanner, account *Account, continuationTimeout time.Duration, closeBody func() error) *openAISSEPolicyDocumentScanner {
	return &openAISSEPolicyDocumentScanner{
		openAISSELineScanner: scanner,
		buffer:               openAISSEPolicyLineBuffer{enabled: account != nil && account.Platform == PlatformOpenAI},
		index:                -1,
		continuationTimeout:  continuationTimeout,
		reader:               openAISSEContinuationReader{scanner: scanner, closeBody: closeBody},
	}
}

func (s *OpenAIGatewayService) openAISSEPolicyContinuationTimeout() time.Duration {
	timeout := s.openAIWSReadTimeout()
	if s.cfg != nil && s.cfg.Gateway.StreamDataIntervalTimeout > 0 {
		interval := time.Duration(s.cfg.Gateway.StreamDataIntervalTimeout) * time.Second
		if timeout <= 0 || interval < timeout {
			timeout = interval
		}
	}
	return timeout
}

// A read is asynchronous only while a partial policy candidate is being
// inspected. Expiry releases the candidate to legacy routing; if that routing
// continues the stream, the already pending read is reused.
type openAISSEContinuationRead struct {
	line       string
	ok         bool
	panicValue any
}

type openAISSEContinuationReader struct {
	scanner   openAISSELineScanner
	closeBody func() error
	pending   <-chan openAISSEContinuationRead
}

func (r *openAISSEContinuationReader) next(deadline time.Time) (line string, ok, expired bool) {
	finishRead := func(read openAISSEContinuationRead) (string, bool, bool) {
		r.pending = nil
		if read.panicValue != nil {
			panic(read.panicValue)
		}
		return read.line, read.ok, false
	}
	if r.pending != nil {
		select {
		case read := <-r.pending:
			return finishRead(read)
		default:
		}
	}
	if r.pending == nil && deadline.IsZero() {
		if !r.scanner.Scan() {
			return "", false, false
		}
		return r.scanner.Text(), true, false
	}
	if !deadline.IsZero() && time.Until(deadline) <= 0 {
		return "", false, true
	}
	if r.pending == nil {
		result := make(chan openAISSEContinuationRead, 1)
		go func() {
			var read openAISSEContinuationRead
			defer func() {
				read.panicValue = recover()
				result <- read
			}()
			read.ok = r.scanner.Scan()
			if read.ok {
				read.line = r.scanner.Text()
			}
		}()
		r.pending = result
	}
	var read openAISSEContinuationRead
	if deadline.IsZero() {
		read = <-r.pending
	} else {
		timer := time.NewTimer(time.Until(deadline))
		defer timer.Stop()
		select {
		case read = <-r.pending:
		case <-timer.C:
			select {
			case read = <-r.pending:
			default:
				return "", false, true
			}
		}
	}
	return finishRead(read)
}

func (r *openAISSEContinuationReader) closePending() {
	if r.pending != nil && r.closeBody != nil {
		_ = r.closeBody()
		// The scanner owns a pooled buffer. Wait for its outstanding read
		// to stop before the caller returns that buffer to the pool.
		<-r.pending
		r.pending = nil
	}
}

func (s *openAISSEPolicyDocumentScanner) Scan() bool {
	if !s.buffer.enabled {
		return s.openAISSELineScanner.Scan()
	}
	s.index++
	for s.index >= len(s.batch.lines) {
		line, ok, expired := s.reader.next(s.buffer.deadline(s.continuationTimeout))
		if expired || !ok {
			s.batch = s.buffer.flush()
			s.index = 0
			return len(s.batch.lines) > 0
		}
		s.batch = s.buffer.add(line)
		s.index = 0
	}
	return true
}

func (s *openAISSEPolicyDocumentScanner) closePending() {
	s.reader.closePending()
}

func (s *openAISSEPolicyDocumentScanner) Text() string {
	if !s.buffer.enabled {
		return s.openAISSELineScanner.Text()
	}
	return s.batch.lines[s.index]
}

func (s *openAISSEPolicyDocumentScanner) observe(c *gin.Context, account *Account, outputStarted, acceptTerminal, recoverBare bool) {
	if s.buffer.enabled && s.index == 0 {
		s.batch.observe(c, account, outputStarted, acceptTerminal, recoverBare, nil)
	}
}

func (s *openAISSEPolicyDocumentScanner) clientPayload() []byte {
	if !s.buffer.enabled || s.index != 0 {
		return nil
	}
	return s.batch.clientPayload
}

func (s *openAISSEPolicyDocumentScanner) clientLine() *string {
	if !s.buffer.enabled {
		return nil
	}
	return s.batch.clientLine(s.index)
}
