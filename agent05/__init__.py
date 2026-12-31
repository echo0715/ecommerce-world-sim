"""agent05: the LLM company agent that plays the sim05 world through its Policy interface (design ch00-ch13).

Exports only LLMAgent, AGENT_VERSION and load_params (ch10.1).  LLMAgent is imported on first use, so importing the
package (or roles alone) does not pull in the model client.
"""
from .roles import load_params

AGENT_VERSION = '0.1.0'

__all__ = ['LLMAgent', 'AGENT_VERSION', 'load_params']


def __getattr__(name):
    if name == 'LLMAgent':
        from .agent import LLMAgent
        return LLMAgent
    raise AttributeError('module %r has no attribute %r' % (__name__, name))
