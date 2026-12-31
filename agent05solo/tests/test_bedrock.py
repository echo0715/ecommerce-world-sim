"""BedrockClient: translation to and from Converse, errors, configs (no network, no credentials)."""
import glob
import os

import pytest

pytest.importorskip('boto3')
from botocore import exceptions as X  # noqa: E402

from agent05solo import bedrock as B  # noqa: E402
from agent05solo.agent import LLMAgent  # noqa: E402
from agent05solo.model import ApiDown, BrokenResponse, RequestRejected, Turn  # noqa: E402
from agent05solo.roles import load_params, load_prices  # noqa: E402
from agent05solo.tests.conftest import needs_world  # noqa: E402
from agent05solo.tests.test_wake import END, Scripted, go, tu  # noqa: E402
from agent05solo.wake import _too_long  # noqa: E402

CONFIGS = sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'configs',
                                        'bedrock_*.json')))
CLAUDE, KIMI = 'global.anthropic.claude-opus-5-6', 'global.moonshotai.kimi-k3.1'
SYSTEM = [{'type': 'text', 'text': 'rules'}]
TOOLS = [{'name': 'end_shift', 'description': 'd', 'input_schema': {'type': 'object', 'properties': {}}, 'strict': True,
          'x-role': 'ops'}]
HISTORY = [{'role': 'user', 'content': [{'type': 'text', 'text': 'day 0'}]},
           {'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': '', 'signature': 'sig'},
                                             {'type': 'redacted_thinking', 'data': 'AAE='},
                                             {'type': 'text', 'text': ' '},
                                             {'type': 'tool_use', 'id': 'functions.end_shift:0', 'name': 'end_shift',
                                              'input': {'n': 1}}]},
           {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'functions.end_shift:0', 'content': 'no',
                                         'is_error': True}]}]
OK = {'output': {'message': {'role': 'assistant', 'content': [
    {'reasoningContent': {'reasoningText': {'text': 'hm', 'signature': 's'}}},
    {'reasoningContent': {'redactedContent': b'\x00\x01'}},
    {'text': 'hi'}, {'toolUse': {'toolUseId': 't1', 'name': 'end_shift', 'input': {'n': 1}}}]}},
    'stopReason': 'tool_use',
    'usage': {'inputTokens': 100, 'outputTokens': 10, 'cacheReadInputTokens': 1000, 'cacheWriteInputTokens': 50,
              'cacheDetails': [{'ttl': '1h', 'inputTokens': 20}, {'ttl': '5m', 'inputTokens': 30}]},
    'ResponseMetadata': {'RequestId': 'r1'}}


class FakeSdk:
    """converse() gives the queued outcomes in order (an exception is raised)."""

    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), []

    def converse(self, **kw):
        self.calls.append(kw)
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def error(code, status=400, message='m'):
    return X.ClientError({'Error': {'Code': code, 'Message': message}, 'ResponseMetadata': {'HTTPStatusCode': status}},
                         'Converse')


def client(*outcomes, model=KIMI, **kw):
    c = B.BedrockClient(model, load_prices(), sleep=lambda s: None, **kw)
    c._client = FakeSdk(*outcomes)
    return c


def assert_valid(kwargs):
    """the request fits botocore's own model of the Converse operation."""
    import boto3
    from botocore.validate import ParamValidator
    sdk = boto3.client('bedrock-runtime', region_name='us-east-1', aws_access_key_id='x', aws_secret_access_key='x')
    report = ParamValidator().validate(kwargs, sdk.meta.service_model.operation_model('Converse').input_shape)
    assert not report.has_errors(), report.generate_report()


def test_request_for_claude():
    c = client(OK, model=CLAUDE, cache_points=True, extra_fields={'output_config': {'effort': '$effort'}}, effort='high')
    c.turn(SYSTEM, HISTORY, TOOLS)
    r = c._client.calls[0]
    assert_valid(r)
    assert r['modelId'] == CLAUDE and r['additionalModelRequestFields'] == {'output_config': {'effort': 'high'}}
    assert r['system'][-1] == {'cachePoint': {'type': 'default', 'ttl': '1h'}}
    assert r['messages'][-1]['content'][-1] == {'cachePoint': {'type': 'default'}}
    a = r['messages'][1]['content']                                       # blank text dropped, empty thinking kept
    assert a[0] == {'reasoningContent': {'reasoningText': {'text': '', 'signature': 'sig'}}}
    assert a[1] == {'reasoningContent': {'redactedContent': b'\x00\x01'}} and len(a) == 3
    res = r['messages'][2]['content'][0]['toolResult']
    assert res['toolUseId'] == a[2]['toolUse']['toolUseId'] == 'functions_end_shift_0' and res['status'] == 'error'
    assert 'cachePoint' not in str(HISTORY)                               # the agent's own messages are untouched


def test_request_for_other_models():
    c = client(OK, extra_fields={'reasoning_effort': '$effort'}, effort='max', send_thinking=False)
    c.turn(SYSTEM, HISTORY, TOOLS)
    r = c._client.calls[0]
    assert_valid(r)
    assert 'cachePoint' not in str(r) and 'status' not in str(r) and 'reasoningContent' not in str(r)
    assert r['additionalModelRequestFields'] == {'reasoning_effort': 'max'}


def test_arn_from_the_environment_is_called_instead_of_the_id(monkeypatch):
    arn = 'arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123'
    for value, called in ((None, KIMI), ('', KIMI), (arn, arn)):
        monkeypatch.delenv('TEST_ARN', raising=False)
        if value is not None:
            monkeypatch.setenv('TEST_ARN', value)
        c = client(OK, arn_env='TEST_ARN')
        t = c.turn(SYSTEM, HISTORY, TOOLS)
        assert_valid(c._client.calls[0])
        assert c._client.calls[0]['modelId'] == called and t.served_model == KIMI and t.usd > 0


def test_reply_and_price():
    t = client(OK).turn(SYSTEM, HISTORY, TOOLS)
    assert [b['type'] for b in t.content] == ['thinking', 'redacted_thinking', 'text', 'tool_use']
    assert t.content[0] == {'type': 'thinking', 'thinking': 'hm', 'signature': 's'} and t.content[1]['data'] == 'AAE='
    assert t.content[3] == {'type': 'tool_use', 'id': 't1', 'name': 'end_shift', 'input': {'n': 1}}
    assert (t.stop_reason, t.served_model, t.msg_id) == ('tool_use', KIMI, 'r1')
    assert t.usage['cache_creation'] == {'ephemeral_5m_input_tokens': 30, 'ephemeral_1h_input_tokens': 20}
    p = load_prices()['models'][KIMI]
    want = (100 * p['input'] + 10 * p['output'] + 1000 * p['cache_read'] + 30 * p['cache_write_5m']
            + 20 * p['cache_write_1h']) / 1e6
    assert t.usd == pytest.approx(want)


@pytest.mark.parametrize('stop, want', [('max_tokens', 'max_tokens'), ('content_filtered', 'refusal'),
                                        ('model_context_window_exceeded', 'max_tokens'), ('end_turn', 'end_turn')])
def test_stop_reasons(stop, want):
    assert client(dict(OK, stopReason=stop)).turn(SYSTEM, HISTORY, TOOLS).stop_reason == want


def test_strings_become_the_values_the_schema_asks_for():
    num, flag = {'anyOf': [{'type': 'number'}, {'type': 'null'}]}, {'anyOf': [{'type': 'boolean'}, {'type': 'null'}]}
    text = {'anyOf': [{'type': 'string'}, {'type': 'null'}]}
    node = {'type': 'object', 'properties': dict(p=num, day={'anyOf': [{'type': 'integer'}, {'type': 'null'}]}, f=flag, s=text,
            lines={'type': 'array', 'items': {'type': 'object', 'properties': {'n': {'type': 'integer'}}}})}
    assert B.typed(node, dict(p='34.99', day='1', f='false', s='7', lines=[{'n': '3'}])) == \
        dict(p=34.99, day=1, f=False, s='7', lines=[{'n': 3}])
    assert B.typed(node, dict(p='null', lines='[{"n": "3"}]')) == dict(p=None, lines=[{'n': 3}])
    for same in (dict(p='cheap', day='1.5', f='1', x='9'), dict(p='true', day=2, f=True, s=None), 'text', None):
        assert B.typed(node, same) == same                                # left for the agent's own check
    assert B.typed({}, {'a': '1'}) == {'a': '1'}


def test_long_context_price_covers_the_cache():
    p = load_prices()['models']['global.openai.gpt-6.2-sol']
    use = dict(input_tokens=0, output_tokens=100000, cache_read_input_tokens=200000, cache_creation_input_tokens=72000)
    assert B.usage_usd(use, p) == pytest.approx(0.02 + 0.18 + 1.0)
    use['cache_creation_input_tokens'] = 100000
    assert B.usage_usd(use, p) == pytest.approx(0.04 + 0.5 + 1.5)


def test_deepseek_reply_is_cleaned():
    tools = [{'name': 'f', 'input_schema': {'type': 'object', 'properties': {'d': {'anyOf': [{'type': 'integer'}, {'type': 'null'}]}}}}]
    resp = dict(output=dict(message=dict(content=[{'text': 'go\n\n<｜DSML｜function_calls'},
                                                  {'toolUse': dict(toolUseId='a', name='f', input={'d': '1'})}])), stopReason='tool_use')
    content = B.from_converse(resp, tools)[0]
    assert content[0]['text'] == 'go' and content[1]['input'] == {'d': 1}


def test_malformed_output_is_a_broken_response():
    with pytest.raises(BrokenResponse):
        client(dict(OK, stopReason='malformed_tool_use')).turn(SYSTEM, HISTORY, TOOLS)


def test_retries_then_api_down(capsys):
    c = client(error('ThrottlingException', 429), error('InternalServerException', 500),
               X.ReadTimeoutError(endpoint_url='u'), OK)
    assert c.turn(SYSTEM, HISTORY, TOOLS).msg_id == 'r1' and c.waited_s > 0
    shown = capsys.readouterr().err
    assert shown.count('next try in') == 3 and 'ThrottlingException' in shown
    c = client(*[error('ServiceUnavailableException', 503)] * 50, backoff=dict(initial_s=1, max_wait_s=2, total_s=5))
    with pytest.raises(ApiDown):
        c.turn(SYSTEM, HISTORY, TOOLS)


def test_expired_credentials_are_read_again(monkeypatch):
    c = client(error('ExpiredTokenException', 403))
    fresh, old = FakeSdk(OK), B.BedrockClient._get_client
    monkeypatch.setattr(B.BedrockClient, '_get_client', lambda self: fresh if self._client is None else old(self))
    assert c.turn(SYSTEM, HISTORY, TOOLS).msg_id == 'r1' and len(fresh.calls) == 1


@pytest.mark.parametrize('err', [error('AccessDeniedException', 403), error('ValidationException'),
                                 X.NoCredentialsError()])
def test_other_errors_are_rejections(err):
    with pytest.raises(RequestRejected) as e:
        client(err).turn(SYSTEM, HISTORY, TOOLS)
    assert _too_long(str(e.value)) is None


@pytest.mark.parametrize('text, tokens', [
    ('prompt is too long: 1200000 tokens > 1000000 maximum', 1200000), ('Input is too long for requested model.', 164001),
    ('The input token count exceeds the maximum context length', 164001)])
def test_context_window_rejections_are_recognised(text, tokens):
    with pytest.raises(RequestRejected) as e:
        client(error('ValidationException', message=text), context_window=164000).turn(SYSTEM, HISTORY, TOOLS)
    assert _too_long(str(e.value))[1] == tokens


def test_region(monkeypatch):
    for k in ('AWS_REGION', 'AWS_DEFAULT_REGION', 'AWS_PROFILE'):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv('AWS_CONFIG_FILE', os.devnull)
    monkeypatch.setenv('AWS_SHARED_CREDENTIALS_FILE', os.devnull)
    monkeypatch.setenv('AWS_BEARER_TOKEN_BEDROCK', 'test')
    monkeypatch.setenv('AWS_EC2_METADATA_DISABLED', 'true')

    def region(**kw):
        return B.BedrockClient(KIMI, load_prices(), **kw)._get_client().meta.region_name
    assert region() == B.DEFAULT_REGION
    monkeypatch.setenv('AWS_REGION', 'us-west-2')
    assert region() == 'us-west-2' and region(region='eu-west-1') == 'eu-west-1'


@pytest.mark.parametrize('path', CONFIGS, ids=os.path.basename)
def test_configs_build_a_priced_client(path):
    p = load_params(path)
    assert p['model']['provider'] == 'bedrock' and 'usd_cap' not in p
    c = LLMAgent(39, params=path).model()
    assert type(c) is B.BedrockClient and c._client is None and c.model_id == p['model']['id']
    assert c.arn_env == p['model']['arn_env'] and c.arn_env.startswith('AWS_BEDROCK_ARN_')
    assert (c.context_window, c.max_tokens) == (p['model']['context_window'], p['model']['max_tokens'])


def test_there_are_configs():
    assert len(CONFIGS) == 6


@needs_world
@pytest.mark.parametrize('append_only', [False, True])
def test_retry_note_stays_with_append_only(tmp_path, append_only):
    """the third attempt adds a note to the last message; append_only keeps it in the later requests of the session."""
    def reply(role, key, msgs):
        if key[3] == 1 and key[4] < 3:
            raise BrokenResponse('bad json')
        if key[3] == 1:
            return Turn([tu('write_notes', {'op': 'append', 'text': 'a'})], 'tool_use', {}, 0.0, 'echo:test')
        return [('end_shift', {'next_wake': END})]
    c = Scripted(reply)
    go(tmp_path, c, params={'model': {'append_only': True}} if append_only else None)
    first = [k[:3] for k in c.keys][0]
    req = {k[3:]: m for k, m in zip(c.keys, c.requests) if k[:3] == first}
    assert ('上一次输出没有被接收' in str(req[(2, 1)][0])) is append_only
    assert (req[(2, 1)][0] == req[(1, 3)][0]) is append_only
