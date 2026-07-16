from .llm import LLM

__all__ = [
    'LLM',
    'Gemini',
    'OpenAIResponses',
]


# Import providers lazily (PEP 562). `import llm` or `from llm import LLM`
# must not transitively require every provider SDK to be installed: accessing
# `Gemini` pulls in google-genai only when actually referenced, and future
# providers follow the same pattern.
def __getattr__(name):
    if name == "Gemini":
        from .gemini import Gemini
        return Gemini
    if name == "OpenAIResponses":
        from .openai import OpenAIResponses
        return OpenAIResponses
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
