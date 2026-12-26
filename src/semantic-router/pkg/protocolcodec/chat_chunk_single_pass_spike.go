package protocolcodec

import (
	"bytes"
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"unicode/utf8"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// Prototype for #9934: one validating scan of a Chat stream chunk, followed by
// the standard library decode. The current default (tolerant) path walks the
// chunk with json.Decoder.Token, strips unknown fields with a map decode, walks
// it again for exact member names, and then decodes it. This scanner replaces
// the three validation passes on the hot path: a chunk with no unknown fields
// takes the fast path, and anything else falls back to the existing code so
// diagnostics and error precedence stay byte-for-byte the same.

var errSpikeFallback = errors.New("chat chunk scanner falls back")

type jsonFastScanner struct {
	data     []byte
	pos      int
	maxDepth int
}

func (s *jsonFastScanner) skipSpace() {
	for s.pos < len(s.data) {
		switch s.data[s.pos] {
		case ' ', '\t', '\n', '\r':
			s.pos++
		default:
			return
		}
	}
}

// isHexDigit and scanJSONString recognize the string grammar encoding/json
// accepts. Escaped keys fall back so case-folded duplicate detection sees the
// decoded key exactly as json.Decoder.Token would.
func isHexDigit(c byte) bool {
	return c >= '0' && c <= '9' || c >= 'a' && c <= 'f' || c >= 'A' && c <= 'F'
}

func (s *jsonFastScanner) scanString() ([]byte, error) {
	if s.pos >= len(s.data) || s.data[s.pos] != '"' {
		return nil, errSpikeFallback
	}
	start := s.pos
	s.pos++
	for s.pos < len(s.data) {
		c := s.data[s.pos]
		switch {
		case c == '"':
			s.pos++
			return s.data[start+1 : s.pos-1], nil
		case c == '\\':
			s.pos++
			if s.pos >= len(s.data) {
				return nil, errSpikeFallback
			}
			switch s.data[s.pos] {
			case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
				s.pos++
			case 'u':
				if s.pos+4 >= len(s.data) {
					return nil, errSpikeFallback
				}
				for k := 1; k <= 4; k++ {
					if !isHexDigit(s.data[s.pos+k]) {
						return nil, errSpikeFallback
					}
				}
				s.pos += 5
			default:
				return nil, errSpikeFallback
			}
		case c < 0x20:
			return nil, errSpikeFallback
		default:
			s.pos++
		}
	}
	return nil, errSpikeFallback
}

func (s *jsonFastScanner) scanNumber() error {
	start := s.pos
	if s.pos < len(s.data) && s.data[s.pos] == '-' {
		s.pos++
	}
	if s.pos >= len(s.data) {
		return errSpikeFallback
	}
	switch {
	case s.data[s.pos] == '0':
		s.pos++
	case s.data[s.pos] >= '1' && s.data[s.pos] <= '9':
		for s.pos < len(s.data) && s.data[s.pos] >= '0' && s.data[s.pos] <= '9' {
			s.pos++
		}
	default:
		return errSpikeFallback
	}
	if s.pos < len(s.data) && s.data[s.pos] == '.' {
		s.pos++
		if s.pos >= len(s.data) || s.data[s.pos] < '0' || s.data[s.pos] > '9' {
			return errSpikeFallback
		}
		for s.pos < len(s.data) && s.data[s.pos] >= '0' && s.data[s.pos] <= '9' {
			s.pos++
		}
	}
	if s.pos < len(s.data) && (s.data[s.pos] == 'e' || s.data[s.pos] == 'E') {
		s.pos++
		if s.pos < len(s.data) && (s.data[s.pos] == '+' || s.data[s.pos] == '-') {
			s.pos++
		}
		if s.pos >= len(s.data) || s.data[s.pos] < '0' || s.data[s.pos] > '9' {
			return errSpikeFallback
		}
		for s.pos < len(s.data) && s.data[s.pos] >= '0' && s.data[s.pos] <= '9' {
			s.pos++
		}
	}
	if s.pos == start {
		return errSpikeFallback
	}
	return nil
}

func (s *jsonFastScanner) literal(text string) error {
	if s.pos+len(text) > len(s.data) || string(s.data[s.pos:s.pos+len(text)]) != text {
		return errSpikeFallback
	}
	s.pos += len(text)
	return nil
}

func (s *jsonFastScanner) value(depth int, shape reflect.Type) error {
	if s.maxDepth <= 0 || depth > s.maxDepth {
		return errSpikeFallback
	}
	s.skipSpace()
	if s.pos >= len(s.data) {
		return errSpikeFallback
	}
	switch c := s.data[s.pos]; c {
	case '{':
		if shape != nil && shape.Kind() != reflect.Struct {
			return errSpikeFallback
		}
		return s.object(depth, shape)
	case '[':
		if shape != nil && shape.Kind() != reflect.Slice && shape.Kind() != reflect.Array {
			return errSpikeFallback
		}
		return s.array(depth, shape)
	case '"':
		_, err := s.scanString()
		return err
	case 't':
		return s.literal("true")
	case 'f':
		return s.literal("false")
	case 'n':
		return s.literal("null")
	default:
		if c != '-' && (c < '0' || c > '9') {
			return errSpikeFallback
		}
		return s.scanNumber()
	}
}

func (s *jsonFastScanner) object(depth int, shape reflect.Type) error {
	s.pos++ // {
	s.skipSpace()
	if s.pos < len(s.data) && s.data[s.pos] == '}' {
		s.pos++
		return nil
	}
	var fields map[string]jsonStructField
	if shape != nil {
		fields = exactJSONStructFields(shape)
	}
	seen := make(map[string]struct{}, 8)
	for {
		s.skipSpace()
		rawKey, err := s.scanString()
		if err != nil {
			return err
		}
		// Escaped keys must be compared after decoding; let the old walker do it.
		if bytes.IndexByte(rawKey, '\\') >= 0 {
			return errSpikeFallback
		}
		key := string(rawKey)
		canonicalKey := strings.ToLower(key)
		if _, duplicate := seen[canonicalKey]; duplicate {
			return errSpikeFallback
		}
		seen[canonicalKey] = struct{}{}
		s.skipSpace()
		if s.pos >= len(s.data) || s.data[s.pos] != ':' {
			return errSpikeFallback
		}
		s.pos++
		var memberShape reflect.Type
		if fields != nil {
			memberType, known := fields[key]
			if !known {
				return errSpikeFallback
			}
			memberShape = exactJSONShape(memberType.typeOf)
		}
		if err := s.value(depth+1, memberShape); err != nil {
			return err
		}
		s.skipSpace()
		if s.pos >= len(s.data) {
			return errSpikeFallback
		}
		switch s.data[s.pos] {
		case ',':
			s.pos++
			continue
		case '}':
			s.pos++
			return nil
		default:
			return errSpikeFallback
		}
	}
}

func (s *jsonFastScanner) array(depth int, shape reflect.Type) error {
	s.pos++ // [
	s.skipSpace()
	if s.pos < len(s.data) && s.data[s.pos] == ']' {
		s.pos++
		return nil
	}
	var elementShape reflect.Type
	if shape != nil {
		elementShape = exactJSONShape(shape.Elem())
	}
	for {
		if err := s.value(depth+1, elementShape); err != nil {
			return err
		}
		s.skipSpace()
		if s.pos >= len(s.data) {
			return errSpikeFallback
		}
		switch s.data[s.pos] {
		case ',':
			s.pos++
			continue
		case ']':
			s.pos++
			return nil
		default:
			return errSpikeFallback
		}
	}
}

// scanChatChunkFast validates one object against shape. Any doubt returns
// false so the caller uses the existing two-pass path.
func scanChatChunkFast(body []byte, shape reflect.Type, maximumDepth int) bool {
	if maximumDepth <= 0 {
		return false
	}
	s := jsonFastScanner{data: body, maxDepth: maximumDepth}
	s.skipSpace()
	if s.pos >= len(s.data) || s.data[s.pos] != '{' {
		return false
	}
	if err := s.object(0, shape); err != nil {
		return false
	}
	s.skipSpace()
	return s.pos == len(s.data)
}

// decodeChatChunkSinglePass attempts the default-policy Chat chunk fast path.
// It reports handled=false whenever the chunk needs the tolerant strip path,
// the usage alias rewrite, or the original error reporting.
func decodeChatChunkSinglePass(body []byte, target *chatChunkWire, policy llmprotocol.Policy) ([]byte, []string, bool) {
	if policy.UnknownFields != llmprotocol.UnknownReject || policy.RejectUnknownUpstreamFields {
		return nil, nil, false
	}
	if len(body) == 0 || len(body) > policy.Limits.BodyBytes {
		return nil, nil, false
	}
	if !hasJSONObjectEnvelope(body) {
		return nil, nil, false
	}
	if !utf8.Valid(body) {
		return nil, nil, false
	}
	if err := validateJSONUnicodeEscapes(body); err != nil {
		return nil, nil, false
	}
	// aliasChatUsageCounters only rewrites usage counters with these names.
	if bytes.Contains(body, []byte(`"input_tokens"`)) || bytes.Contains(body, []byte(`"output_tokens"`)) {
		return nil, nil, false
	}
	if !scanChatChunkFast(body, exactJSONShape(reflect.TypeOf(target)), policy.Limits.JSONDepth) {
		return nil, nil, false
	}
	var probe chatChunkWire
	decoder := json.NewDecoder(bytes.NewReader(body))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&probe); err != nil {
		return nil, nil, false
	}
	if err := requireEOF(decoder); err != nil {
		return nil, nil, false
	}
	*target = probe
	return body, nil, true
}
