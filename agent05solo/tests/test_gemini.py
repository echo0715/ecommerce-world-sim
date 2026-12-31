"""GeminiClient: translation to and from generateContent, errors, configs (no network, no key)."""
import glob
import os

import httpx
import pytest

from agent05solo import gemini as G
from agent05solo.agent import LLMAgent
from agent05solo.model import AnthropicClient, ApiDown, BrokenResponse, ModelMismatch, RequestRejected
from agent05solo.roles import load_params, load_prices
from agent05solo.wake import _too_long

CONFIGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'configs')
ID = 'gemini-4-carbon'
SYSTEM = [{'type': 'text', 'text': 'rules'}]
TOOLS = [{'name': 'f', 'description': 'd', 'input_schema': {'type': 'object', 'properties': {}}, 'strict': True, 'x-role': 'ops'}]
USER = [{'role': 'user', 'content': [{'type': 'text', 'text': 'day 0'}]}]


def reply(*parts, finish='STOP', **kw):
    return dict(candidates=[dict(content=dict(role='model', parts=list(parts)), finishReason=finish)], responseId='r1', modelVersion=ID,
                usageMetadata=dict(promptTokenCount=1100, cachedContentTokenCount=1000, candidatesTokenCount=10, thoughtsTokenCount=30), **kw)


PARTS = [{'text': 'hm', 'thought': True}, {'text': 'go'}, {'functionCall': {'id': 'a', 'name': 'f', 'args': {'n': 1}}, 'thoughtSignature': 'S1'},
         {'functionCall': {'name': 'f'}}, {'text': '', 'thoughtSignature': 'S2'}]


def client(*outcomes, **kw):
    """outcomes in order: a dict (200), (status, text) or an exception."""
    c, left = G.GeminiClient(ID, load_prices(), sleep=lambda s: None, api_key='k', **kw), list(outcomes)
    c.seen = []

    def handle(request):
        c.seen.append(request)
        out = left.pop(0)
        if isinstance(out, Exception):
            raise out
        return httpx.Response(200, json=out) if isinstance(out, dict) else httpx.Response(out[0], text=out[1])
    c._client = httpx.Client(transport=httpx.MockTransport(handle), headers={'x-goog-api-key': 'k'})
    return c


def test_reply_price_and_round_trip():
    c = client(reply(*PARTS))
    t = c.turn(SYSTEM, USER, TOOLS)
    assert [b['type'] for b in t.content] == ['text', 'redacted_thinking', 'tool_use', 'tool_use', 'redacted_thinking']
    assert t.stop_reason == 'tool_use' and t.content[3]['id'] == 'call_r1_3' and t.content[3]['input'] == {}
    assert t.usd == pytest.approx((100 * 4 + 1000 * 0.2 + 40 * 20) / 1e6)
    back = USER + [{'role': 'assistant', 'content': t.content}, {'role': 'user', 'content': [
        {'type': 'tool_result', 'tool_use_id': 'a', 'content': 'ok'},
        {'type': 'tool_result', 'tool_use_id': 'call_r1_3', 'content': 'bad', 'is_error': True}, {'type': 'text', 'text': 'note'}]}]
    _, model, user = G.to_contents(back)
    assert model == {'role': 'model', 'parts': [
        {'text': 'go'}, {'functionCall': {'id': 'a', 'name': 'f', 'args': {'n': 1}}, 'thoughtSignature': 'S1'},
        {'functionCall': {'id': 'call_r1_3', 'name': 'f', 'args': {}}}, {'text': '', 'thoughtSignature': 'S2'}]}
    assert user['parts'] == [{'functionResponse': {'id': 'a', 'name': 'f', 'response': {'output': 'ok'}}},
                             {'functionResponse': {'id': 'call_r1_3', 'name': 'f', 'response': {'error': 'bad'}}}, {'text': 'note'}]


def test_request():
    c = client(reply({'text': 'x'}), effort='high', max_tokens=32768)
    assert c.turn(SYSTEM, USER, TOOLS).stop_reason == 'end_turn'
    r = c.seen[0]
    assert str(r.url) == G.BASE_URL + '/models/gemini-4-carbon:generateContent'
    body = c.request(SYSTEM, USER, TOOLS)
    assert body['generationConfig'] == {'maxOutputTokens': 32768, 'thinkingConfig': {'thinkingLevel': 'HIGH'}}
    assert body['tools'] == [{'functionDeclarations': [{'name': 'f', 'description': 'd', 'parametersJsonSchema': TOOLS[0]['input_schema']}]}]


@pytest.mark.parametrize('resp, want', [
    (reply({'text': 'x'}, finish='MAX_TOKENS'), 'max_tokens'), (reply(finish='SAFETY'), 'refusal'),
    (dict(promptFeedback=dict(blockReason='OTHER')), 'refusal'), (reply(finish='MALFORMED_FUNCTION_CALL'), BrokenResponse),
    (reply(), BrokenResponse), (reply({'text': '', 'thoughtSignature': 'S'}), BrokenResponse), ({}, BrokenResponse),
    (reply(finish='MISSING_THOUGHT_SIGNATURE'), RequestRejected), (dict(reply({'text': 'x'}), modelVersion='gemini-9'), ModelMismatch)])
def test_stop_reasons(resp, want):
    if isinstance(want, str):
        assert client(resp).turn(SYSTEM, USER, TOOLS).stop_reason == want
    else:
        with pytest.raises(want):
            client(resp).turn(SYSTEM, USER, TOOLS)


def test_errors(capsys):
    c = client((429, 'RESOURCE_EXHAUSTED'), (503, 'x'), httpx.ReadTimeout('t'), reply({'text': 'x'}))
    assert c.turn(SYSTEM, USER, TOOLS).msg_id == 'r1' and c.waited_s > 0
    assert capsys.readouterr().err.count('next try in') == 3
    with pytest.raises(ApiDown):
        client(*[(500, 'x')] * 9, backoff=dict(initial_s=1, max_wait_s=2, total_s=5)).turn(SYSTEM, USER, TOOLS)
    with pytest.raises(RequestRejected):
        client((403, 'PERMISSION_DENIED')).turn(SYSTEM, USER, TOOLS)
    with pytest.raises(RequestRejected) as e:
        client((400, 'The input token count (1200000) exceeds the maximum number of tokens allowed (1048576).')).turn(SYSTEM, USER, TOOLS)
    assert _too_long(str(e.value))


@pytest.mark.parametrize('name, cls, var', [('gemini_4_carbon', G.GeminiClient, 'GEMINI_API_KEY'),
                                            ('alibaba_qwen4_max', AnthropicClient, 'DASHSCOPE_API_KEY')])
def test_configs_build_a_priced_client(monkeypatch, name, cls, var):
    path, = glob.glob(os.path.join(CONFIGS, name + '*.json'))
    monkeypatch.setenv(var, 'k')
    p = load_params(path)
    c = LLMAgent(39, params=path).model()
    assert type(c) is cls and c._client is None and c._api_key == 'k' and c.model_id == p['model']['id'] and 'usd_cap' not in p
