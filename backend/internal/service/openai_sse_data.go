package service

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"strings"

	"github.com/tidwall/gjson"
)

type openAISSEDataAccumulator struct {
	lines     []string
	eventName string
}

func (a *openAISSEDataAccumulator) AddLine(line string, fn func(string, []byte)) {
	if fn == nil {
		return
	}
	trimmedLine := strings.TrimRight(line, "\r\n")
	if data, ok := extractOpenAISSEDataLine(trimmedLine); ok {
		a.lines = append(a.lines, data)
		return
	}
	if name, ok := extractOpenAISSEEventLine(trimmedLine); ok {
		a.eventName = name
	}
	if strings.TrimSpace(trimmedLine) == "" {
		a.Flush(fn)
	}
}

func (a *openAISSEDataAccumulator) Flush(fn func(string, []byte)) {
	if fn == nil {
		return
	}
	eventName := a.eventName
	a.eventName = ""
	emitOpenAISSEDataPayloads(a.lines, func(data []byte) { fn(eventName, data) })
	clear(a.lines)
	a.lines = a.lines[:0]
}

func forEachOpenAISSEDataPayload(body string, fn func([]byte)) {
	if fn == nil || strings.TrimSpace(body) == "" {
		return
	}
	forEachOpenAISSEDataPayloadWithName(body, func(_ string, data []byte) { fn(data) })
}

func forEachOpenAISSEDataPayloadWithName(body string, fn func(string, []byte)) {
	if fn == nil || strings.TrimSpace(body) == "" {
		return
	}
	var acc openAISSEDataAccumulator
	for _, line := range strings.Split(body, "\n") {
		acc.AddLine(line, fn)
	}
	acc.Flush(fn)
}

func forEachOpenAISSEFrame(body string, fn func(string, []byte)) {
	if fn == nil {
		return
	}
	forEachOpenAISSEFrameWithName(body, func(eventName string, data []byte) {
		fn(effectiveOpenAISSEEventType(data, eventName), data)
	})
}

func forEachOpenAISSEFrameWithName(body string, fn func(string, []byte)) {
	if fn == nil || strings.TrimSpace(body) == "" {
		return
	}
	var parser openAICompatSSEFrameParser
	emit := func(frame openAICompatSSEFrame, ok bool) {
		if !ok {
			return
		}
		emitData := func(value string) {
			value = strings.TrimSpace(value)
			if value == "" || value == "[DONE]" {
				return
			}
			data := []byte(value)
			fn(frame.EventType, data)
		}
		if gjson.Valid(frame.Data) {
			emitData(frame.Data)
			return
		}
		for _, value := range strings.Split(frame.Data, "\n") {
			emitData(value)
		}
	}
	for _, line := range strings.Split(body, "\n") {
		emit(parser.AddLine(strings.TrimRight(line, "\r")))
	}
	emit(parser.Finish())
}

func emitOpenAISSEDataPayloads(lines []string, fn func([]byte)) {
	if fn == nil || len(lines) == 0 {
		return
	}
	if len(lines) == 1 {
		emitOpenAISSEDataPayload(lines[0], fn)
		return
	}
	joined := strings.Join(lines, "\n")
	if gjson.Valid(joined) {
		emitOpenAISSEDataPayload(joined, fn)
		return
	}
	for _, line := range lines {
		emitOpenAISSEDataPayload(line, fn)
	}
}

func emitOpenAISSEDataPayload(data string, fn func([]byte)) {
	data = strings.TrimSpace(data)
	if data == "" || data == "[DONE]" {
		return
	}
	fn([]byte(data))
}

// patchOpenAIClientPolicySSELines works on one already bounded SSE event.
// It returns the original joined data for classification by line-based callers.
func patchOpenAIClientPolicySSELines(account *Account, lines []string) []byte {
	if account == nil || account.Platform != PlatformOpenAI || len(lines) == 0 {
		return nil
	}
	return patchOpenAISSELines(lines, func(payload []byte) ([]byte, bool) {
		return patchOpenAIClientPolicyPayload(payload, openAIPolicyRejectionCode(account, payload))
	})
}

// patchOpenAIClientPolicySSEBody rewrites a raw SSE fallback only on the client
// copy. Independent frames keep their original bytes (including CRLF).
func patchOpenAIClientPolicySSEBody(account *Account, body []byte) []byte {
	if account == nil || account.Platform != PlatformOpenAI || len(body) == 0 {
		return body
	}
	lines := strings.SplitAfter(string(body), "\n")
	start := 0
	for i, line := range lines {
		if strings.TrimSpace(line) == "" {
			patchOpenAIClientPolicySSELines(account, lines[start:i])
			start = i + 1
		}
	}
	patchOpenAIClientPolicySSELines(account, lines[start:])
	return []byte(strings.Join(lines, ""))
}

func patchOpenAISSELines(lines []string, patch func([]byte) ([]byte, bool)) []byte {
	var indexes []int
	var dataLines []string
	for i, line := range lines {
		if data, ok := extractOpenAISSEDataLine(strings.TrimRight(line, "\r\n")); ok {
			indexes = append(indexes, i)
			dataLines = append(dataLines, data)
		}
	}
	if len(dataLines) == 0 {
		// An image proxy may label a complete JSON error as text/event-stream.
		// Keep the raw JSON fallback's bytes unless the error code needs repair.
		body := []byte(strings.Join(lines, ""))
		if patched, changed := patch(body); changed {
			lines[0] = string(patched)
			for i := 1; i < len(lines); i++ {
				lines[i] = ""
			}
		}
		return nil
	}
	replaceData := func(index int, old, updated string) {
		line := lines[index]
		trimmed := strings.TrimRight(line, "\r\n")
		prefix := trimmed[:len(trimmed)-len(old)]
		lines[index] = prefix + updated + line[len(trimmed):]
	}
	joined := []byte(strings.Join(dataLines, "\n"))
	if !gjson.ValidBytes(joined) {
		// Keep the existing compatibility behavior for separate complete JSON
		// documents in consecutive data lines without an event delimiter.
		for i, data := range dataLines {
			payload := []byte(data)
			if patched, changed := patch(payload); changed {
				replaceData(indexes[i], data, string(patched))
			}
		}
		return nil
	}
	if patched, changed := patch(joined); changed {
		parts := strings.Split(string(patched), "\n")
		if len(parts) != len(dataLines) {
			// A compact JSON value plus empty data lines is an equivalent SSE
			// payload, even when inserting the code changes JSON line breaks.
			var compact bytes.Buffer
			if err := json.Compact(&compact, patched); err != nil {
				return joined
			}
			parts = make([]string, len(dataLines))
			parts[0] = compact.String()
		}
		for i, data := range dataLines {
			replaceData(indexes[i], data, parts[i])
		}
	}
	return joined
}

// openAISSEPartialJSON holds only syntactically incomplete JSON objects, within
// the existing SSE event limits. Malformed or independent data lines retain
// their original line-based processing and are never held for a blank line.
type openAISSEPartialJSON struct {
	lines []string
	data  string
}

func isIncompleteOpenAISSEJSON(data string) bool {
	if !strings.HasPrefix(strings.TrimSpace(data), "{") || gjson.Valid(data) {
		return false
	}
	var value json.RawMessage
	return errors.Is(json.NewDecoder(strings.NewReader(data)).Decode(&value), io.ErrUnexpectedEOF)
}

func (p *openAISSEPartialJSON) start(line string) bool {
	data, ok := extractOpenAISSEDataLine(line)
	if !ok || !isIncompleteOpenAISSEJSON(data) {
		return false
	}
	p.lines = append(p.lines, line)
	p.data = data
	return true
}

// appendLine accepts a continuation only while the combined data is valid or
// genuinely incomplete. A complete independent JSON document after a broken
// prefix must still proceed through the original handler immediately.
func (p *openAISSEPartialJSON) appendLine(line string) (accepted, complete bool) {
	if len(p.lines) == 0 {
		return false, false
	}
	data, ok := extractOpenAISSEDataLine(line)
	if !ok {
		if strings.HasPrefix(line, ":") {
			p.lines = append(p.lines, line)
			return true, false
		}
		return false, false
	}
	joined := p.data + "\n" + data
	complete = json.Valid([]byte(joined))
	if !complete && !isIncompleteOpenAISSEJSON(joined) {
		return false, false
	}
	p.lines = append(p.lines, line)
	p.data = joined
	return true, complete
}

func (p *openAISSEPartialJSON) take() []string {
	lines := p.lines
	p.lines = nil
	p.data = ""
	return lines
}
