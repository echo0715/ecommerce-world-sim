"""AnthropicClient endpoint options and the API key lookup (no network)."""
import os

import pytest

from agent05solo import agent
from agent05solo.model import AnthropicClient
from agent05solo.roles import HarnessError, load_params, load_prices

CFG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'configs',
                   'tinker_kimi_k31_pro_solo.json')          # agent05solo: Kimi K3.1 Pro, solo


def test_tinker_config_loads_and_is_priced():
    p = load_params(CFG)
    mid = p['model']['id']
    assert p['model']['context_window'] == 262144 and 'usd_cap' not in p
    assert mid == 'moonshotai/Kimi-K3.1-Pro:peft:262144' and p['model']['reply_block_order'] == 'thinking_text_tools'
    assert p['day_minutes'] == 3360 and p['research_pool_min'] == 1680
    assert mid in load_prices()['models']
    c = AnthropicClient(mid, load_prices(), base_url=p['model']['base_url'], api_key='tml-test')
    assert c.base_url.startswith('https://') and c._client is None          # nothing built, no network


def test_sdk_client_gets_base_url_and_key():
    pytest.importorskip('anthropic')
    c = AnthropicClient('claude-opus-5-5', load_prices(), base_url='https://example.invalid/anthropic/api',
                        api_key='tml-test')
    sdk = c._get_client()
    assert str(sdk.base_url).startswith('https://example.invalid/anthropic/api')
    assert sdk.api_key == 'tml-test'


def test_api_key_lookup(tmp_path, monkeypatch):
    m = {'api_key_env': 'AGENT05_TEST_KEY', 'api_key_dotenv': 'tinker_key'}
    monkeypatch.delenv('AGENT05_TEST_KEY', raising=False)
    assert agent.api_key({}) is None                                        # SDK default lookup
    env = tmp_path / '.env'
    env.write_text('other=1\ntinker_key="tml-fromfile"\n')
    assert agent.api_key(m, dotenv_path=str(env)) == 'tml-fromfile'
    monkeypatch.setenv('AGENT05_TEST_KEY', 'tml-fromenv')
    assert agent.api_key(m, dotenv_path=str(env)) == 'tml-fromenv'          # the environment wins
    monkeypatch.delenv('AGENT05_TEST_KEY')
    with pytest.raises(HarnessError):
        agent.api_key(m, dotenv_path=str(tmp_path / 'missing.env'))
