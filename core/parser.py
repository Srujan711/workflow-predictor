"""
AST-based workflow parser.

Two-pass strategy:
  Pass 1 — collect imports and module-level variable assignments to build an import map.
  Pass 2 — walk all function definitions, detect behavioral signatures within each.

Output: list[DetectedNode] — one per detected behavioral event in the code.
"""

import ast
import hashlib
from dataclasses import dataclass, field
from typing import Optional

from signatures.llm_calls import (
    LLM_LIBRARY_PATTERNS,
    LLM_NODE_DECORATORS,
    LLM_VARIABLE_NAME_HINTS,
    LLM_METHOD_HINTS,
    is_likely_model_name,
    get_confidence_for_variable,
)
from signatures.tool_calls import (
    TOOL_DECORATOR_PATTERNS,
    TOOL_LIST_KWARGS,
    HTTP_CALL_PATTERNS,
    FILE_IO_BUILTINS,
    FILE_IO_MODULES,
    SUBPROCESS_PATTERNS,
    DATABASE_PATTERNS,
    RETRIEVAL_PATTERNS,
    TOOL_METHOD_HINTS,
    looks_like_tool_dict,
)
from signatures.routing import (
    looks_like_node_name,
    is_terminal,
    get_routing_confidence,
)
from signatures.loops import (
    RETRY_LIBRARY_PATTERNS,
    MAX_ITERATION_HINTS,
    UNBOUNDED_LOOP_PATTERNS,
    classify_loop,
)


# ── Output type ───────────────────────────────────────────────────────────────

@dataclass
class DetectedNode:
    function_name: str
    type: str                       # "llm_call" | "tool_call" | "router" | "loop" | "unknown"
    line_number: int
    model: Optional[str] = None
    tools: list[str] = field(default_factory=list)
    confidence: float = 1.0
    metadata: dict = field(default_factory=dict)


@dataclass
class ParseResult:
    nodes: list[DetectedNode]
    code_hash: str
    framework: str                  # best-guess framework
    import_map: dict[str, str]      # var_name → resolved library
    warnings: list[str] = field(default_factory=list)


# ── Import map ────────────────────────────────────────────────────────────────

class ImportResolver:
    """
    Builds a two-level map:
      1. direct_imports:   alias → full module  (from langchain_anthropic import ChatAnthropic)
      2. instance_map:     var_name → class_name (llm = ChatAnthropic(...))
      3. class_to_lib:     class_name → module   (ChatAnthropic → langchain_anthropic)
    """

    def __init__(self):
        self.direct_imports: dict[str, str] = {}      # name → module
        self.class_to_lib: dict[str, str] = {}        # ClassName → module
        self.instance_map: dict[str, str] = {}        # var → ClassName
        self.model_map: dict[str, str] = {}           # var → model name from constructor kwarg
        self.retry_decorators: dict[str, str] = {}    # decorator_name → library

    def process_import(self, node: ast.Import):
        for alias in node.names:
            name = alias.asname or alias.name
            self.direct_imports[name] = alias.name

    def process_import_from(self, node: ast.ImportFrom):
        module = node.module or ""
        for alias in node.names:
            name = alias.asname or alias.name
            self.direct_imports[name] = module
            self.class_to_lib[name] = module

        # Detect retry library imports
        for rp in RETRY_LIBRARY_PATTERNS:
            if module == rp.import_name or module.startswith(rp.import_name + "."):
                for alias in node.names:
                    name = alias.asname or alias.name
                    if name in rp.decorator_names:
                        self.retry_decorators[name] = rp.import_name

    def process_assignment(self, node: ast.Assign):
        """Track: llm = ChatOpenAI(model="gpt-4o")"""
        if not isinstance(node.value, ast.Call):
            return
        call = node.value
        class_name = self._extract_call_name(call)
        if not class_name:
            return
        model_name = self.get_model_name(call)
        for target in node.targets:
            if isinstance(target, ast.Name):
                self.instance_map[target.id] = class_name
                if model_name:
                    self.model_map[target.id] = model_name

    def resolve(self, name: str) -> Optional[str]:
        """
        Given a variable or class name, return the originating library module.
        Returns None if unresolvable.
        """
        # Direct import: `import anthropic` → name is "anthropic"
        if name in self.direct_imports:
            return self.direct_imports[name]
        # Instance: llm → ChatOpenAI → langchain_openai
        if name in self.instance_map:
            class_name = self.instance_map[name]
            return self.class_to_lib.get(class_name)
        return None

    def is_llm_class(self, class_name: str) -> bool:
        lib = self.class_to_lib.get(class_name)
        if not lib:
            return False
        for pat in LLM_LIBRARY_PATTERNS:
            if class_name in pat.class_names and any(
                lib == imp or lib.startswith(imp + ".") for imp in pat.import_names
            ):
                return True
        return False

    def is_llm_variable(self, var_name: str) -> tuple[bool, float]:
        """Returns (is_llm, confidence)."""
        lib = self.resolve(var_name)
        if lib:
            for pat in LLM_LIBRARY_PATTERNS:
                if any(lib == imp or lib.startswith(imp + ".") for imp in pat.import_names):
                    return True, 0.95
        # Heuristic fallback
        confidence = get_confidence_for_variable(var_name)
        return confidence > 0.3, confidence

    def get_model_name(self, call_node: ast.Call) -> Optional[str]:
        """Extract model name from a call node's keyword arguments."""
        for kw in call_node.keywords:
            if kw.arg == "model" and isinstance(kw.value, ast.Constant):
                return str(kw.value.value)
        # Also check positional arg 0 for some libraries
        if call_node.args and isinstance(call_node.args[0], ast.Constant):
            val = str(call_node.args[0].value)
            if is_likely_model_name(val):
                return val
        return None

    @staticmethod
    def _extract_call_name(call: ast.Call) -> Optional[str]:
        if isinstance(call.func, ast.Name):
            return call.func.id
        if isinstance(call.func, ast.Attribute):
            return call.func.attr
        return None


# ── Framework detection ───────────────────────────────────────────────────────

FRAMEWORK_SIGNALS: dict[str, list[str]] = {
    "langgraph": ["langgraph", "StateGraph", "add_node", "add_edge", "compile"],
    "crewai": ["crewai", "Crew", "Agent", "Task", "crew.kickoff"],
    "autogen": ["autogen", "AssistantAgent", "UserProxyAgent", "GroupChat"],
    "haystack": ["haystack", "Pipeline", "component"],
    "dspy": ["dspy", "ChainOfThought", "Predict", "Module"],
    "llamaindex": ["llama_index", "QueryEngine", "ReActAgent"],
}


def detect_framework(resolver: ImportResolver) -> str:
    all_imports = set(resolver.direct_imports.values()) | set(resolver.class_to_lib.values())
    all_names = set(resolver.direct_imports.keys()) | set(resolver.class_to_lib.keys())

    for framework, signals in FRAMEWORK_SIGNALS.items():
        hits = sum(
            1 for s in signals
            if any(s in imp for imp in all_imports) or s in all_names
        )
        if hits >= 2:
            return framework
    return "custom"


# ── Node detectors ────────────────────────────────────────────��───────────────

class NodeDetector:
    """Walks a single FunctionDef and emits DetectedNode objects."""

    def __init__(self, resolver: ImportResolver, func_name: str):
        self.resolver = resolver
        self.func_name = func_name
        self.nodes: list[DetectedNode] = []

    # ── LLM detection ──

    def _check_llm_call(self, call: ast.Call, lineno: int):
        """Check if `call` is an LLM invocation."""
        func = call.func
        model = None
        confidence = 0.0
        lib = None

        if isinstance(func, ast.Attribute):
            # e.g. client.messages.create(...)  or  llm.invoke(...)
            obj_name = self._resolve_root_name(func.value)
            method = func.attr

            if obj_name:
                is_llm, conf = self.resolver.is_llm_variable(obj_name)
                if is_llm and method in self._all_llm_methods():
                    confidence = conf
                    lib = self.resolver.resolve(obj_name)
                    model = self.resolver.get_model_name(call)
                    if not model:
                        model = self._lookup_model_from_instance(obj_name)
                elif method in LLM_METHOD_HINTS:
                    # Low-confidence heuristic
                    confidence = get_confidence_for_variable(obj_name) * 0.6

        elif isinstance(func, ast.Name):
            # e.g. litellm.completion(model=...) already reduced to bare name
            lib = self.resolver.resolve(func.id)
            if lib:
                for pat in LLM_LIBRARY_PATTERNS:
                    if any(lib.startswith(imp) for imp in pat.import_names):
                        confidence = 0.85
                        model = self.resolver.get_model_name(call)
                        break

        if confidence >= 0.3:
            self.nodes.append(DetectedNode(
                function_name=self.func_name,
                type="llm_call",
                line_number=lineno,
                model=model,
                confidence=confidence,
                metadata={"library": lib},
            ))

    def _all_llm_methods(self) -> set[str]:
        methods = set()
        for pat in LLM_LIBRARY_PATTERNS:
            for m in pat.call_methods:
                # "messages.create" → just "create" for attribute matching
                methods.add(m.split(".")[-1])
        return methods

    def _resolve_root_name(self, node: ast.expr) -> Optional[str]:
        """Extract the leftmost Name from a chain like a.b.c → 'a'."""
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            return self._resolve_root_name(node.value)
        return None

    def _lookup_model_from_instance(self, var_name: str) -> Optional[str]:
        """Look up the model name captured when the variable was instantiated."""
        return self.resolver.model_map.get(var_name)

    # ── Tool detection ──

    def _check_tool_call(self, call: ast.Call, lineno: int):
        """Check if `call` is a tool invocation (HTTP, file I/O, DB, subprocess)."""
        func = call.func
        tool_type = None
        target = None

        if isinstance(func, ast.Attribute):
            obj_name = self._resolve_root_name(func.value)
            method = func.attr
            lib = self.resolver.resolve(obj_name) if obj_name else None

            if lib:
                for module, methods in HTTP_CALL_PATTERNS.items():
                    if (lib == module or lib.startswith(module + ".")) and method in methods:
                        tool_type = "tool_http"
                        target = lib
                        break
                if not tool_type:
                    for module, methods in SUBPROCESS_PATTERNS.items():
                        if lib == module and method in methods:
                            tool_type = "tool_subprocess"
                            target = "subprocess"
                            break
                if not tool_type:
                    for module, methods in DATABASE_PATTERNS.items():
                        if lib == module and method in methods:
                            tool_type = "tool_db"
                            target = lib
                            break
                if not tool_type:
                    for module, methods in RETRIEVAL_PATTERNS.items():
                        if lib == module and method in methods:
                            tool_type = "tool_retrieval"
                            target = lib
                            break

        elif isinstance(func, ast.Name):
            if func.id in FILE_IO_BUILTINS:
                tool_type = "tool_file"
                target = "filesystem"

        if tool_type:
            self.nodes.append(DetectedNode(
                function_name=self.func_name,
                type="tool_call",
                line_number=lineno,
                confidence=0.9,
                metadata={"tool_type": tool_type, "target": target},
            ))

    def _check_tools_kwarg(self, call: ast.Call, lineno: int) -> list[str]:
        """Extract tool names from tools=[...] in LLM call sites."""
        tool_names = []
        for kw in call.keywords:
            if kw.arg in TOOL_LIST_KWARGS:
                if isinstance(kw.value, ast.List):
                    for elt in kw.value.elts:
                        if isinstance(elt, ast.Name):
                            tool_names.append(elt.id)
                        elif isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            tool_names.append(elt.value)
                        elif isinstance(elt, ast.Dict):
                            keys = {
                                k.value for k in elt.keys
                                if isinstance(k, ast.Constant) and isinstance(k.value, str)
                            }
                            if looks_like_tool_dict(keys):
                                name_idx = next(
                                    (i for i, k in enumerate(elt.keys)
                                     if isinstance(k, ast.Constant) and k.value == "name"),
                                    None,
                                )
                                if name_idx is not None:
                                    v = elt.values[name_idx]
                                    if isinstance(v, ast.Constant):
                                        tool_names.append(str(v.value))
        return tool_names

    # ── Router detection ──

    def _analyze_returns(self, func_body: list) -> tuple[list[str], bool]:
        """
        Collect all string return values in a function.
        Returns (string_values, all_returns_are_strings).
        """
        string_returns = []
        non_string_returns = 0

        for node in ast.walk(ast.Module(body=func_body, type_ignores=[])):
            if isinstance(node, ast.Return) and node.value is not None:
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    string_returns.append(node.value.value)
                else:
                    non_string_returns += 1

        all_strings = non_string_returns == 0 and len(string_returns) > 0
        return string_returns, all_strings

    # ── Loop detection ──

    def _check_while_loop(self, loop: ast.While, lineno: int):
        is_while_true = (
            isinstance(loop.test, ast.Constant) and loop.test.value in (True, 1)
        )

        # Check for break statements
        has_break = any(isinstance(n, ast.Break) for n in ast.walk(loop))

        # Check for max iteration guards
        loop_src = ast.dump(loop)
        has_max_guard = any(hint in loop_src for hint in MAX_ITERATION_HINTS)

        risk_level, confidence = classify_loop(
            is_while_true=is_while_true,
            has_break=has_break,
            has_max_guard=has_max_guard,
            has_retry_decorator=False,
            retry_has_limit=False,
        )

        self.nodes.append(DetectedNode(
            function_name=self.func_name,
            type="loop",
            line_number=lineno,
            confidence=confidence,
            metadata={
                "loop_type": "while_true" if is_while_true else "while_condition",
                "risk_level": risk_level,
                "has_break": has_break,
                "has_max_guard": has_max_guard,
            },
        ))

    # ── Main walk ──

    def walk(self, func_def: ast.FunctionDef):
        # Collect decorator names
        decorator_names = []
        for dec in func_def.decorator_list:
            if isinstance(dec, ast.Name):
                decorator_names.append(dec.id)
            elif isinstance(dec, ast.Attribute):
                decorator_names.append(dec.attr)
            elif isinstance(dec, ast.Call):
                if isinstance(dec.func, ast.Name):
                    decorator_names.append(dec.func.id)
                elif isinstance(dec.func, ast.Attribute):
                    decorator_names.append(dec.func.attr)

        # Check for retry decorators
        for dec_name in decorator_names:
            if dec_name in self.resolver.retry_decorators:
                lib = self.resolver.retry_decorators[dec_name]
                rp = next((r for r in RETRY_LIBRARY_PATTERNS if r.import_name == lib), None)
                # Check if a stop/limit is configured
                has_limit = self._retry_has_limit(func_def.decorator_list, dec_name)
                risk_level, conf = classify_loop(
                    is_while_true=False,
                    has_break=False,
                    has_max_guard=has_limit,
                    has_retry_decorator=True,
                    retry_has_limit=has_limit,
                )
                self.nodes.append(DetectedNode(
                    function_name=self.func_name,
                    type="loop",
                    line_number=func_def.lineno,
                    confidence=conf,
                    metadata={
                        "loop_type": "retry_decorator",
                        "decorator": dec_name,
                        "library": lib,
                        "risk_level": risk_level,
                        "has_limit": has_limit,
                    },
                ))

        # Check for LLM node decorators
        if any(d in LLM_NODE_DECORATORS for d in decorator_names):
            self.nodes.append(DetectedNode(
                function_name=self.func_name,
                type="llm_call",
                line_number=func_def.lineno,
                confidence=0.85,
                metadata={"detection": "llm_node_decorator"},
            ))

        # Check for @tool decorator
        is_tool_func = False
        for dec_name in decorator_names:
            for tp in TOOL_DECORATOR_PATTERNS:
                if dec_name == tp.decorator_name:
                    lib = self.resolver.direct_imports.get(dec_name, "")
                    if not tp.source_module or lib == tp.source_module or lib.startswith(tp.source_module):
                        is_tool_func = True
                        break

        if is_tool_func:
            self.nodes.append(DetectedNode(
                function_name=self.func_name,
                type="tool_call",
                line_number=func_def.lineno,
                confidence=0.95,
                metadata={"detection": "tool_decorator"},
            ))
            return  # Tool functions: no need to analyze body further

        # Router detection: analyze return values
        string_returns, all_strings = self._analyze_returns(func_def.body)
        node_like_returns = [s for s in string_returns if looks_like_node_name(s)]
        if len(node_like_returns) >= 2:
            routing_conf = get_routing_confidence(
                branch_count=len(node_like_returns),
                all_strings=all_strings,
            )
            if routing_conf >= 0.5:
                self.nodes.append(DetectedNode(
                    function_name=self.func_name,
                    type="router",
                    line_number=func_def.lineno,
                    confidence=routing_conf,
                    metadata={
                        "destinations": list(set(node_like_returns)),
                        "has_terminal": any(is_terminal(s) for s in node_like_returns),
                    },
                ))

        # Check for try/except blocks wrapping the function body
        has_try_except = any(
            isinstance(n, ast.Try)
            for n in ast.walk(ast.Module(body=func_def.body, type_ignores=[]))
        )

        # Walk function body for calls and loops
        tool_names_at_llm_calls: list[str] = []
        for node in ast.walk(ast.Module(body=func_def.body, type_ignores=[])):
            if isinstance(node, ast.Call):
                lineno = getattr(node, "lineno", func_def.lineno)
                self._check_llm_call(node, lineno)
                self._check_tool_call(node, lineno)
                tools = self._check_tools_kwarg(node, lineno)
                tool_names_at_llm_calls.extend(tools)
            elif isinstance(node, ast.While):
                self._check_while_loop(node, getattr(node, "lineno", func_def.lineno))

        # Propagate has_try_except to all LLM call detections in this function
        for n in self.nodes:
            if n.type == "llm_call" and n.function_name == self.func_name:
                n.metadata["has_try_except"] = has_try_except

        # Attach tool names to the last detected LLM call node in this function
        if tool_names_at_llm_calls:
            llm_nodes = [n for n in self.nodes if n.type == "llm_call" and n.function_name == self.func_name]
            if llm_nodes:
                llm_nodes[-1].tools = list(set(tool_names_at_llm_calls))

    def _retry_has_limit(self, decorators: list, target_name: str) -> bool:
        """Check if a retry decorator call includes a stop/max_tries argument."""
        for dec in decorators:
            if not isinstance(dec, ast.Call):
                continue
            dec_name = None
            if isinstance(dec.func, ast.Name):
                dec_name = dec.func.id
            elif isinstance(dec.func, ast.Attribute):
                dec_name = dec.func.attr
            if dec_name != target_name:
                continue
            # Check kwargs for stop/max_tries/attempts/tries
            limit_kwargs = {"stop", "max_tries", "attempts", "tries", "max_attempts"}
            for kw in dec.keywords:
                if kw.arg in limit_kwargs:
                    return True
            # Check for stop_after_attempt in positional args
            for arg in dec.args:
                if isinstance(arg, ast.Call):
                    fn = arg.func
                    fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                    if "stop_after_attempt" in fn_name or "max_tries" in fn_name:
                        return True
        return False


# ── Two-pass parser ───────────────────────────────────────────────────────────

def parse(source_code: str) -> ParseResult:
    """
    Main entry point. Parses a Python source string and returns a ParseResult.
    """
    warnings: list[str] = []

    # Hash the source for deduplication
    code_hash = hashlib.sha256(source_code.encode()).hexdigest()[:16]

    # Parse AST — fail fast on syntax errors
    try:
        tree = ast.parse(source_code)
    except SyntaxError as e:
        return ParseResult(
            nodes=[],
            code_hash=code_hash,
            framework="unknown",
            import_map={},
            warnings=[f"SyntaxError: {e}"],
        )

    # ── Pass 1: build import map ──
    resolver = ImportResolver()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            resolver.process_import(node)
        elif isinstance(node, ast.ImportFrom):
            resolver.process_import_from(node)
        elif isinstance(node, ast.Assign):
            resolver.process_assignment(node)

    framework = detect_framework(resolver)

    # ── Pass 2: detect nodes per function ──
    all_detected: list[DetectedNode] = []
    function_names: set[str] = set()

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        func_name = node.name
        function_names.add(func_name)
        detector = NodeDetector(resolver, func_name)
        detector.walk(node)
        all_detected.extend(detector.nodes)

    # Warn about dynamic / unresolvable patterns
    unknown_count = sum(1 for n in all_detected if n.type == "unknown")
    if unknown_count > 0:
        warnings.append(f"{unknown_count} node(s) could not be confidently typed.")

    low_conf = sum(1 for n in all_detected if n.confidence < 0.5)
    if low_conf > 0:
        warnings.append(
            f"{low_conf} detection(s) have confidence < 0.5 — prediction may be incomplete."
        )

    if not all_detected:
        warnings.append(
            "No behavioral signatures detected. "
            "The code may use dynamic imports, lambdas, or framework patterns not yet covered."
        )

    import_map = {k: v for k, v in resolver.direct_imports.items()}

    return ParseResult(
        nodes=all_detected,
        code_hash=code_hash,
        framework=framework,
        import_map=import_map,
        warnings=warnings,
    )
