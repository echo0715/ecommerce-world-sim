"""Amazon Bedrock client: the same turn() as model.AnthropicClient, over the Converse API (boto3).

Selected by params model.provider = 'bedrock'.  One client for every model Bedrock serves through Converse (Claude, Kimi,
DeepSeek, Qwen, ...): the agent keeps working with Anthropic-format blocks, this module translates both ways, so traces
and replay are the same as with the other client.  Params read from `model`: id (model id or inference profile, e.g.
global.moonshotai.kimi-k3.1), region (None = AWS_REGION / the AWS profile, else us-east-1), max_tokens, timeout_s,
max_retries, context_window, extra_fields (additionalModelRequestFields; the value "$effort" stands for model.effort, so
each model gets it in its own spelling), cache_points (True = explicit prompt caching; only for models that take cachePoint
in Converse), send_thinking (False = earlier thinking is left out of the requests, for a model that rejects it) and
arn_env (name of an environment variable; when it is set, its value, e.g. the ARN of a tagged application inference
profile, is what gets called instead of id; id still names the model in prices and results).
Credentials: the standard AWS lookup (AWS_BEARER_TOKEN_BEDROCK, access keys, profile, SSO, instance role); never traced.
Differences from AnthropicClient: tool `strict` is not sent (schema errors are caught by the agent's own checks);
Converse does not name the served model, so ModelMismatch cannot occur.
Failures: throttling, 5xx, timeouts, connection errors and expired credentials -> backoff (credentials are read again),
then ApiDown; malformed model output -> BrokenResponse; anything else -> RequestRejected.
"""
import base64
import json
import os
import re
import sys

from .model import AnthropicClient, ApiDown, BrokenResponse, RequestRejected, Turn, build_request, usage_usd

DEFAULT_REGION = 'us-east-1'
RETRY_CODES = {'ThrottlingException', 'TooManyRequestsException', 'ServiceUnavailableException', 'InternalServerException',
               'ModelTimeoutException', 'ModelNotReadyException', 'ModelErrorException', 'RequestTimeout'}
EXPIRED_CODES = {'ExpiredTokenException', 'ExpiredToken', 'RequestExpired'}
STOP = {'guardrail_intervened': 'refusal', 'content_filtered': 'refusal',
        'model_context_window_exceeded': 'max_tokens', 'stop_sequence': 'end_turn'}
MALFORMED = ('malformed_model_output', 'malformed_tool_use')
KNOWN_TOO_LONG = re.compile(r'prompt is too long: \d+ tokens? > \d+|However, you requested \d+ tokens \(\d+ in the messages')
TOO_LONG = re.compile(r'(input|prompt|context)[^.]{0,60}(too long|too large|exceed)|too many input tokens|'
                      r'exceeds?[^.]{0,60}(context (window|length)|input tokens?)|maximum context length', re.I)
_BAD_ID = re.compile(r'[^a-zA-Z0-9_-]')
_DSML = re.compile(r'\s*<｜DSML｜function_calls>?\s*\Z')      # DeepSeek V3.2: start of its tool markup, left in the text
_JSON_TYPES = {'integer': int, 'number': (int, float), 'boolean': bool, 'array': list, 'object': dict, 'null': type(None)}


def _tool_id(x):
    """Converse takes only [a-zA-Z0-9_-]{1,64} (some models write ids like functions.name:0)."""
    return _BAD_ID.sub('_', str(x))[-64:]


def _fill_effort(x, effort):
    """x with every value "$effort" replaced by the effort level."""
    if isinstance(x, dict):
        return {k: _fill_effort(v, effort) for k, v in x.items()}
    return effort if x == '$effort' else x


def to_blocks(content, claude, send_thinking=True):
    """Anthropic-format content (a string or blocks) -> Converse content blocks."""
    if isinstance(content, str):
        content = [{'type': 'text', 'text': content}]
    out = []
    for b in content:
        kind = b['type']
        if kind == 'text':
            if b['text'].strip():                                    # Converse rejects blank text
                out.append({'text': b['text']})
        elif kind in ('thinking', 'redacted_thinking') and not send_thinking:
            continue
        elif kind == 'thinking':
            r = {'text': b.get('thinking') or ''}
            if b.get('signature'):
                r['signature'] = b['signature']
            if r['text'] or 'signature' in r:
                out.append({'reasoningContent': {'reasoningText': r}})
        elif kind == 'redacted_thinking':
            out.append({'reasoningContent': {'redactedContent': base64.b64decode(b['data'])}})
        elif kind == 'tool_use':
            out.append({'toolUse': {'toolUseId': _tool_id(b['id']), 'name': b['name'], 'input': b['input']}})
        elif kind == 'tool_result':
            res = {'toolUseId': _tool_id(b['tool_use_id']), 'content': [{'text': b['content'] or '-'}]}
            if claude and b.get('is_error'):                         # `status` is not accepted by every model
                res['status'] = 'error'
            out.append({'toolResult': res})
        else:
            raise RequestRejected('no Converse form for a %r block' % kind)
    return out


def to_converse(req, extra_fields=None, cache_points=False, send_thinking=True):
    """keyword arguments of converse() from those of messages.create (model.build_request)."""
    claude = 'anthropic.' in req['model']
    system = []
    for b in req['system']:
        if b['text'].strip():
            system.append({'text': b['text']})
        if cache_points and b.get('cache_control') and system:
            system.append({'cachePoint': {'type': 'default', 'ttl': b['cache_control'].get('ttl', '5m')}})
    messages = [{'role': m['role'], 'content': to_blocks(m['content'], claude, send_thinking)} for m in req['messages']]
    if cache_points and messages:
        messages[-1]['content'].append({'cachePoint': {'type': 'default'}})
    out = dict(modelId=req['model'], system=system, messages=messages, inferenceConfig={'maxTokens': req['max_tokens']},
               toolConfig={'tools': [{'toolSpec': {'name': t['name'], 'description': t['description'],
                                                   'inputSchema': {'json': t['input_schema']}}} for t in req['tools']],
                           'toolChoice': {'auto': {}}})
    if extra_fields:
        out['additionalModelRequestFields'] = _fill_effort(extra_fields, req['extra_body']['output_config']['effort'])
    return out


def typed(node, v):
    """v with strings turned back into the JSON values the schema asks for.  Bedrock hands over DeepSeek's arguments of
    nullable parameters (anyOf [number, null]) as strings ("34.99").  A string stays as it is where the schema takes
    strings, and where it is not a value of a type the schema names: then the agent's own check reports it."""
    alts = [a for a in node.get('anyOf') or (node,) if isinstance(a, dict)]
    types = {a.get('type') for a in alts}
    if isinstance(v, str) and types <= set(_JSON_TYPES):
        try:
            x = json.loads(v)
        except ValueError:
            return v
        if not any(isinstance(x, _JSON_TYPES[t]) and (t == 'boolean') == isinstance(x, bool) for t in types):
            return v
        v = x
    for a in alts:
        if isinstance(v, dict) and a.get('type') == 'object':
            props = a.get('properties') or {}
            return {k: typed(props[k], x) if k in props else x for k, x in v.items()}
        if isinstance(v, list) and a.get('type') == 'array' and isinstance(a.get('items'), dict):
            return [typed(a['items'], x) for x in v]
    return v


def from_converse(resp, tools=()):
    """(Anthropic-format content, stop_reason, usage) of a converse() response; tools: the definitions that were sent."""
    content, schemas = [], {t['name']: t['input_schema'] for t in tools or ()}
    for b in ((resp.get('output') or {}).get('message') or {}).get('content') or []:
        if 'text' in b:
            content.append({'type': 'text', 'text': _DSML.sub('', b['text'])})
        elif 'toolUse' in b:
            u = b['toolUse']
            content.append({'type': 'tool_use', 'id': u['toolUseId'], 'name': u['name'],
                            'input': typed(schemas.get(u['name'], {}), u.get('input'))})
        elif 'reasoningContent' in b:
            r = b['reasoningContent']
            if 'reasoningText' in r:
                t = {'type': 'thinking', 'thinking': r['reasoningText'].get('text') or ''}
                if r['reasoningText'].get('signature'):
                    t['signature'] = r['reasoningText']['signature']
                content.append(t)
            else:
                content.append({'type': 'redacted_thinking',
                                'data': base64.b64encode(r['redactedContent']).decode('ascii')})
        else:
            raise BrokenResponse('unknown Converse block %s' % sorted(b))
    u = resp.get('usage') or {}
    write = u.get('cacheWriteInputTokens') or 0
    by_ttl = {d.get('ttl'): d.get('inputTokens') or 0 for d in u.get('cacheDetails') or ()}
    w1 = min(by_ttl.get('1h', 0), write)
    usage = dict(input_tokens=u.get('inputTokens') or 0, output_tokens=u.get('outputTokens') or 0,
                 cache_read_input_tokens=u.get('cacheReadInputTokens') or 0, cache_creation_input_tokens=write,
                 cache_creation=dict(ephemeral_5m_input_tokens=write - w1, ephemeral_1h_input_tokens=w1))
    stop = resp.get('stopReason')
    return content, STOP.get(stop, stop), usage


class BedrockClient(AnthropicClient):
    """AnthropicClient's interface over bedrock-runtime Converse.  Built without network, like its parent."""

    def __init__(self, model_id, prices, *, region=None, extra_fields=None, cache_points=False, send_thinking=True,
                 context_window=1000000, arn_env=None, **kw):
        super().__init__(model_id, prices, **kw)
        self.region, self.extra_fields, self.cache_points = region, extra_fields, bool(cache_points)
        self.send_thinking, self.context_window = bool(send_thinking), int(context_window)
        self.arn_env = arn_env

    def _get_client(self):
        if self._client is None:
            import boto3
            from botocore.config import Config
            session = boto3.Session()
            cfg = Config(read_timeout=self.timeout_s, connect_timeout=30, tcp_keepalive=True,
                         retries={'total_max_attempts': self.max_retries + 1, 'mode': 'standard'})
            self._client = session.client('bedrock-runtime', config=cfg,
                                          region_name=self.region or os.environ.get('AWS_REGION') or session.region_name
                                          or DEFAULT_REGION)
        return self._client

    def request(self, system, messages, tools):
        req = build_request(self.model_id, system, messages, tools, self.effort, self.max_tokens)
        out = to_converse(req, self.extra_fields, self.cache_points, self.send_thinking)
        arn = os.environ.get(self.arn_env, '').strip() if self.arn_env else ''
        return dict(out, modelId=arn) if arn else out

    def _rejected(self, key, err):
        """RequestRejected; a context-window rejection is put in the words wake.py knows (it ends the session only)."""
        text = str(err)
        if TOO_LONG.search(text) and not KNOWN_TOO_LONG.search(text):
            text = 'prompt is too long: %d tokens > %d (%s)' % (self.context_window + 1, self.context_window, text)
        return RequestRejected('Bedrock on %r: %s' % (key, text))

    def turn(self, system, messages, tools, key=None):
        """one converse call.  Raises ApiDown, RequestRejected or BrokenResponse."""
        from botocore import exceptions as X
        req = self.request(system, messages, tools)
        wait, waited = float(self.backoff['initial_s']), 0.0
        while True:
            try:
                resp = self._get_client().converse(**req)
                break
            except X.ClientError as e:
                code = str(e.response.get('Error', {}).get('Code'))
                status = int(e.response.get('ResponseMetadata', {}).get('HTTPStatusCode') or 0)
                if code in EXPIRED_CODES:
                    self._client = None                              # read the credentials again after the wait
                elif code not in RETRY_CODES and status not in (408, 429) and status < 500:
                    raise self._rejected(key, e) from e
                err = e
            except (X.HTTPClientError, X.ConnectionError) as e:      # timeouts, dropped or refused connections
                err = e
            except X.BotoCoreError as e:                             # no credentials, no region, bad parameters
                raise self._rejected(key, e) from e
            if waited + wait > float(self.backoff['total_s']):
                raise ApiDown('Bedrock unavailable on %r after %.0f s of backoff: %r' % (key, waited, err)) from err
            print('Bedrock: %s; next try in %.0f s' % (str(err)[:300], wait), file=sys.stderr, flush=True)
            self._sleep(wait)
            waited += wait
            self.waited_s += wait
            wait = min(wait * 2, float(self.backoff['max_wait_s']))
        if resp.get('stopReason') in MALFORMED:
            raise BrokenResponse(resp['stopReason'])
        content, stop, usage = from_converse(resp, tools)
        return Turn(content, stop, usage, usage_usd(usage, self.price), self.model_id,
                    str((resp.get('ResponseMetadata') or {}).get('RequestId') or ''))
