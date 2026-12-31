"""Gemini API client: the same turn() as model.AnthropicClient, over generateContent (plain HTTPS, httpx).

Selected by params model.provider = 'gemini'.  The agent keeps working with Anthropic-format blocks, this module
translates both ways, so traces and replay are the same as with the other clients.  Params read from `model`: id,
base_url (None = Google's), api_key_env / api_key_dotenv (the key goes into a header, never into a URL or trace),
max_tokens (thinking included), timeout_s, context_window; model.effort is sent as thinkingLevel (low, medium, high).
Thought signatures: Gemini attaches an opaque signature to a part and wants it back on the same part.  It is kept as a
redacted_thinking block right before the block it belongs to (or as the last block: then it had no visible part).
Failures: 408, 429, 5xx, timeouts and connection errors -> backoff, then ApiDown; malformed or empty output ->
BrokenResponse; anything else -> RequestRejected; another model answering -> ModelMismatch.
"""
import sys

from .bedrock import KNOWN_TOO_LONG, TOO_LONG
from .model import AnthropicClient, ApiDown, BrokenResponse, ModelMismatch, RequestRejected, Turn, build_request, \
    usage_usd

BASE_URL = 'https://generativelanguage.googleapis.com/v1beta'
REFUSED = {'SAFETY', 'RECITATION', 'LANGUAGE', 'BLOCKLIST', 'PROHIBITED_CONTENT', 'SPII'}


def to_contents(messages):
    """Anthropic-format messages -> Gemini contents."""
    out, names = [], {}
    for m in messages:
        content = m['content']
        if isinstance(content, str):
            content = [{'type': 'text', 'text': content}]
        parts, sig = [], None
        for b in content:
            kind = b['type']
            if kind == 'redacted_thinking':
                if sig is not None:
                    parts.append({'text': '', 'thoughtSignature': sig})
                sig = b['data']
                continue
            if kind == 'text':
                if not b['text'].strip() and sig is None:
                    continue
                part = {'text': b['text']}
            elif kind == 'tool_use':
                names[b['id']] = b['name']
                part = {'functionCall': {'id': b['id'], 'name': b['name'], 'args': b['input']}}
            elif kind == 'tool_result':
                part = {'functionResponse': {'id': b['tool_use_id'], 'name': names[b['tool_use_id']],
                                             'response': {'error' if b.get('is_error') else 'output': b['content']}}}
            else:
                raise RequestRejected('no Gemini form for a %r block' % kind)
            if sig is not None:
                part['thoughtSignature'], sig = sig, None
            parts.append(part)
        if sig is not None:
            parts.append({'text': '', 'thoughtSignature': sig})
        out.append({'role': 'model' if m['role'] == 'assistant' else 'user', 'parts': parts})
    return out


def to_gemini(req):
    """JSON body of generateContent from the arguments of messages.create (model.build_request)."""
    return dict(
        systemInstruction={'parts': [{'text': b['text']} for b in req['system'] if b['text'].strip()]},
        contents=to_contents(req['messages']),
        tools=[{'functionDeclarations': [{'name': t['name'], 'description': t['description'],
                                          'parametersJsonSchema': t['input_schema']} for t in req['tools']]}],
        toolConfig={'functionCallingConfig': {'mode': 'AUTO'}},
        generationConfig={'maxOutputTokens': req['max_tokens'], 'thinkingConfig': {
            'thinkingLevel': req['extra_body']['output_config']['effort'].upper()}})


def from_gemini(resp):
    """(Anthropic-format content, stop_reason, usage) of a generateContent response."""
    u = resp.get('usageMetadata') or {}
    cached = u.get('cachedContentTokenCount') or 0
    usage = dict(input_tokens=(u.get('promptTokenCount') or 0) - cached, cache_read_input_tokens=cached,
                 cache_creation_input_tokens=0,
                 output_tokens=(u.get('candidatesTokenCount') or 0) + (u.get('thoughtsTokenCount') or 0))
    cands = resp.get('candidates') or []
    if not cands:
        if (resp.get('promptFeedback') or {}).get('blockReason'):
            return [], 'refusal', usage
        raise BrokenResponse('no candidates')
    content, calls = [], 0
    for i, p in enumerate((cands[0].get('content') or {}).get('parts') or []):
        if p.get('thoughtSignature'):
            content.append({'type': 'redacted_thinking', 'data': p['thoughtSignature']})
        if p.get('thought'):
            continue
        if 'functionCall' in p:
            f = p['functionCall']
            calls += 1
            content.append({'type': 'tool_use', 'id': f.get('id') or 'call_%s_%d' % (resp.get('responseId') or 'x', i),
                            'name': f['name'], 'input': f.get('args') or {}})
        elif p.get('text'):
            content.append({'type': 'text', 'text': p['text']})
        elif 'text' not in p:
            raise BrokenResponse('unknown Gemini part %s' % sorted(p))
    reason = cands[0].get('finishReason')
    if reason in REFUSED:
        return content, 'refusal', usage
    if reason == 'MAX_TOKENS':
        return content, 'max_tokens', usage
    if reason == 'MISSING_THOUGHT_SIGNATURE':
        raise RequestRejected('Gemini: %s' % reason)
    if reason != 'STOP' or not any(b['type'] != 'redacted_thinking' for b in content):
        raise BrokenResponse('finishReason %s, %d parts' % (reason, len(content)))
    return content, 'tool_use' if calls else 'end_turn', usage


class GeminiClient(AnthropicClient):
    """AnthropicClient's interface over generateContent.  Built without network, like its parent."""

    def __init__(self, model_id, prices, *, context_window=1000000, **kw):
        super().__init__(model_id, prices, **kw)
        self.context_window = int(context_window)

    def _get_client(self):
        if self._client is None:
            import httpx
            self._client = httpx.Client(timeout=httpx.Timeout(self.timeout_s, connect=30.0),
                                        headers={'x-goog-api-key': self._api_key or ''})
        return self._client

    def request(self, system, messages, tools):
        return to_gemini(build_request(self.model_id, system, messages, tools, self.effort, self.max_tokens))

    def turn(self, system, messages, tools, key=None):
        """one generateContent call.  Raises ApiDown, RequestRejected, BrokenResponse or ModelMismatch."""
        import httpx
        req = self.request(system, messages, tools)
        url = '%s/models/%s:generateContent' % ((self.base_url or BASE_URL).rstrip('/'), self.model_id)
        wait, waited = float(self.backoff['initial_s']), 0.0
        while True:
            try:
                r = self._get_client().post(url, json=req)
                if r.status_code == 200:
                    break
                err = 'HTTP %d: %s' % (r.status_code, r.text[:500])
                if r.status_code not in (408, 429) and r.status_code < 500:
                    if TOO_LONG.search(err) and not KNOWN_TOO_LONG.search(err):
                        err = 'prompt is too long: %d tokens > %d (%s)' % (self.context_window + 1, self.context_window, err)
                    raise RequestRejected('Gemini on %r: %s' % (key, err))
            except httpx.TransportError as e:                        # timeouts, dropped or refused connections
                err = repr(e)
            if waited + wait > float(self.backoff['total_s']):
                raise ApiDown('Gemini unavailable on %r after %.0f s of backoff: %s' % (key, waited, err))
            print('Gemini: %s; next try in %.0f s' % (' '.join(err.split())[:300], wait), file=sys.stderr, flush=True)
            self._sleep(wait)
            waited += wait
            self.waited_s += wait
            wait = min(wait * 2, float(self.backoff['max_wait_s']))
        try:
            resp = r.json()
        except ValueError as e:
            raise BrokenResponse('reply is not JSON') from e
        content, stop, usage = from_gemini(resp)
        served = str(resp.get('modelVersion') or self.model_id).split('/')[-1]
        out = Turn(content, stop, usage, usage_usd(usage, self.price), served, str(resp.get('responseId') or ''))
        if not served.startswith(self.model_id):
            raise ModelMismatch(out, self.model_id)
        return out
