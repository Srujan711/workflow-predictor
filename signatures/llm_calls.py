"""
LLM call detection patterns.

Identifies calls that invoke a language model, regardless of framework.
Matching strategy: import map resolution + call shape analysis.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class LLMLibraryPattern:
    """Defines how a library's LLM client is used."""
    import_names: list[str]        # module names to watch for in imports
    class_names: list[str]         # class names that instantiate an LLM client
    call_methods: list[str]        # method names that trigger an LLM call
    model_kwarg: Optional[str]     # kwarg that holds the model name, e.g. "model"
    model_arg_index: Optional[int] # positional arg index for model name, if any


# All known LLM libraries and how they're invoked
LLM_LIBRARY_PATTERNS: list[LLMLibraryPattern] = [
    # Anthropic SDK (direct)
    LLMLibraryPattern(
        import_names=["anthropic"],
        class_names=["Anthropic", "AsyncAnthropic"],
        call_methods=["messages.create", "messages.stream", "complete"],
        model_kwarg="model",
        model_arg_index=None,
    ),
    # LangChain Anthropic wrapper
    LLMLibraryPattern(
        import_names=["langchain_anthropic", "langchain.chat_models"],
        class_names=["ChatAnthropic", "AnthropicLLM"],
        call_methods=["invoke", "ainvoke", "stream", "astream", "predict", "generate"],
        model_kwarg="model",
        model_arg_index=None,
    ),
    # OpenAI SDK (direct)
    LLMLibraryPattern(
        import_names=["openai"],
        class_names=["OpenAI", "AsyncOpenAI", "AzureOpenAI"],
        call_methods=["chat.completions.create", "completions.create", "complete"],
        model_kwarg="model",
        model_arg_index=None,
    ),
    # LangChain OpenAI wrapper
    LLMLibraryPattern(
        import_names=["langchain_openai", "langchain.chat_models"],
        class_names=["ChatOpenAI", "AzureChatOpenAI", "OpenAI"],
        call_methods=["invoke", "ainvoke", "stream", "astream", "predict", "generate"],
        model_kwarg="model",
        model_arg_index=None,
    ),
    # Google / Gemini
    LLMLibraryPattern(
        import_names=["google.generativeai", "langchain_google_genai"],
        class_names=["GenerativeModel", "ChatGoogleGenerativeAI"],
        call_methods=["generate_content", "invoke", "ainvoke"],
        model_kwarg="model",
        model_arg_index=None,
    ),
    # Cohere
    LLMLibraryPattern(
        import_names=["cohere", "langchain_cohere"],
        class_names=["Client", "AsyncClient", "ChatCohere"],
        call_methods=["chat", "generate", "invoke"],
        model_kwarg="model",
        model_arg_index=None,
    ),
    # Mistral
    LLMLibraryPattern(
        import_names=["mistralai", "langchain_mistralai"],
        class_names=["Mistral", "ChatMistralAI"],
        call_methods=["chat.complete", "invoke", "ainvoke"],
        model_kwarg="model",
        model_arg_index=None,
    ),
    # LiteLLM (generic proxy)
    LLMLibraryPattern(
        import_names=["litellm"],
        class_names=[],
        call_methods=["completion", "acompletion"],
        model_kwarg="model",
        model_arg_index=None,
    ),
    # Ollama
    LLMLibraryPattern(
        import_names=["ollama", "langchain_ollama"],
        class_names=["Client", "AsyncClient", "OllamaLLM", "ChatOllama"],
        call_methods=["chat", "generate", "invoke", "ainvoke"],
        model_kwarg="model",
        model_arg_index=None,
    ),
]

# Known model name prefixes/patterns for model inference from string literals
MODEL_NAME_PATTERNS: list[str] = [
    "gpt-", "o1", "o3", "o4",
    "claude-", "claude_",
    "gemini-", "gemini_",
    "mistral-", "mistral_",
    "llama", "mixtral",
    "command-", "command_",
    "deepseek-",
    "qwen",
]

# Decorator names that indicate a function is an LLM node
LLM_NODE_DECORATORS: list[str] = [
    "llm_node",
    "agent_node",
    "llm_step",
    "ai_node",
]

# Variable name heuristics — low-confidence signals
LLM_VARIABLE_NAME_HINTS: list[str] = [
    "llm", "model", "chat", "client", "ai", "assistant",
    "gpt", "claude", "gemini", "agent_llm", "researcher_llm",
    "writer_llm", "supervisor_llm", "coder_llm", "reviewer_llm",
]

# Method name heuristics on unresolved objects — low-confidence
LLM_METHOD_HINTS: list[str] = [
    "invoke", "ainvoke", "generate", "predict", "complete",
    "chat", "stream", "astream",
]


def is_likely_model_name(s: str) -> bool:
    """Check if a string literal looks like a model identifier."""
    s_lower = s.lower()
    return any(s_lower.startswith(prefix) for prefix in MODEL_NAME_PATTERNS)


def get_confidence_for_variable(var_name: str) -> float:
    """
    Estimate detection confidence based on variable name alone.
    Used when import resolution fails.
    """
    name_lower = var_name.lower()
    if any(hint == name_lower for hint in LLM_VARIABLE_NAME_HINTS):
        return 0.5
    if any(hint in name_lower for hint in LLM_VARIABLE_NAME_HINTS):
        return 0.35
    return 0.0
