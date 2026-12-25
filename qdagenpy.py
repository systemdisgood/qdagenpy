#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
===============================================================================
 qdagenpy — Cross-Platform Python 3 AI Agent with In-Process MCP Router
===============================================================================
 Single self-contained file. No local modules, no pip/uv packages.

 Features:
  - 100% Python Standard Library
  - Compatible with Python 3.5–3.8 (Windows 7) and Python 3.9–3.13+
    on Windows, Linux, and macOS
  - In-process MCP Router and MCP Servers (no fork/pipes/stdio daemons)
  - HTTP/1.1 and HTTPS (TLS) via `http.client` + `ssl`, with Bearer or custom
    API key headers (LM Studio, llama.cpp, vLLM, OpenAI, Polza.ai, OpenRouter)
  - Built-in MCP servers:
      memory       — short personal facts/preferences (memory.txt)
      workspace    — general working files & nested folders (workspace/)
      scripts      — executable automation/computation scripts ONLY (scripts/)
      datastorage  — topic-folder knowledge base with backups (datastorage/)
      skills       — topic-folder agent skills & action logs (skills/)
  - All files live next to qdagenpy.py:
      qdagenpy.conf, soul.md, mcp_servers.conf, memory.txt,
      workspace/, scripts/, datastorage/, skills/
  - Explicit user confirmation (y/n) before every MCP action
  - Console framing: "you", "thk", "bot", "mcp" on their own lines
===============================================================================
"""

import datetime
import http.client
import json
import os
import re
import shlex
import shutil
import ssl
import subprocess
import sys

try:
    import readline  # Proper UTF-8 Backspace & line editing on Linux/macOS
except ImportError:
    readline = None

# Default LLM connection settings (written into initial qdagenpy.conf)
DEFAULT_LLM_HOST = "127.0.0.1"
DEFAULT_LLM_PORT = 1234
DEFAULT_LLM_PATH = "/v1/chat/completions"
DEFAULT_LLM_MODEL = "local-model"
DEFAULT_LLM_REASONING_EFFORT = "medium"
DEFAULT_LLM_ENABLE_THINKING = 1
DEFAULT_HTTP_TIMEOUT_SEC = 0  # 0 = unlimited wait for long reasoning models

MAX_AGENT_TOOL_ROUNDS = 20
SCRIPT_DEFAULT_TIMEOUT = 30
SCRIPT_MAX_TIMEOUT = 120

TOPIC_ALLOWED_EXTS = (".txt", ".md", ".markdown")


# =============================================================================
#  Section 1: Console Encoding, UTF-8 Sanitization & Cross-Platform Sandbox
# =============================================================================

def setup_console_io():
    """
    Configure stdin/stdout/stderr safely across Linux, macOS, and legacy
    Windows 7 consoles (e.g., cp866/cp1251) so broken terminal bytes never
    become lone UTF-16 surrogates (U+D800..U+DFFF).
    """
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except Exception:
                pass


def _has_surrogate(text):
    """Return True if `text` contains any UTF-16 surrogate code point (U+D800..U+DFFF)."""
    for ch in text:
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF:
            return True
    return False


def _strip_surrogates(text):
    """Remove all UTF-16 surrogate code points (U+D800..U+DFFF) from `text`."""
    return "".join(ch for ch in text if not (0xD800 <= ord(ch) <= 0xDFFF))


def sanitize_text(text):
    """
    Guarantee that `text` contains zero lone surrogate code points
    (U+D800..U+DFFF) and is always encodable as valid UTF-8.
    """
    if not isinstance(text, str):
        return text
    if not _has_surrogate(text):
        return text
    try:
        recovered = text.encode("utf-8", errors="surrogateescape").decode("utf-8", errors="ignore")
    except Exception:
        recovered = text
    return _strip_surrogates(recovered)


def sanitize_obj(obj):
    """Recursively sanitize every string inside nested dicts/lists/tuples."""
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, list):
        return [sanitize_obj(item) for item in obj]
    if isinstance(obj, tuple):
        return [sanitize_obj(item) for item in obj]
    if isinstance(obj, dict):
        return {sanitize_text(str(k)): sanitize_obj(v) for k, v in obj.items()}
    return obj


def safe_print(text=""):
    """Print text safely even if the terminal encoding lacks some glyphs."""
    clean = sanitize_text(str(text))
    try:
        print(clean, flush=True)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        safe_bytes = clean.encode(enc, errors="replace")
        print(safe_bytes.decode(enc, errors="replace"), flush=True)


def safe_stderr(text):
    """Write diagnostic output to stderr without raising UnicodeEncodeError."""
    clean = sanitize_text(str(text))
    try:
        sys.stderr.write(clean)
        sys.stderr.flush()
    except UnicodeEncodeError:
        enc = getattr(sys.stderr, "encoding", None) or "utf-8"
        safe_bytes = clean.encode(enc, errors="replace")
        sys.stderr.write(safe_bytes.decode(enc, errors="replace"))
        sys.stderr.flush()


def safe_input(prompt=""):
    """
    Read a line from stdin safely across Windows, Linux, and macOS.
    Falls back to reading raw bytes from `sys.stdin.buffer` on any encoding
    error and strips all lone surrogate characters.
    Returns None on EOF or Ctrl+C.
    """
    clean_prompt = sanitize_text(prompt)
    try:
        raw = input(clean_prompt)
        return sanitize_text(raw)
    except (KeyboardInterrupt, EOFError):
        return None
    except UnicodeError:
        if hasattr(sys.stdin, "buffer"):
            try:
                raw_bytes = sys.stdin.buffer.readline()
                if not raw_bytes:
                    return None
                enc = getattr(sys.stdin, "encoding", None) or "utf-8"
                decoded = raw_bytes.decode(enc, errors="ignore")
                return sanitize_text(decoded.rstrip("\r\n"))
            except (KeyboardInterrupt, EOFError):
                return None
        return ""


def get_base_dir():
    """Return the absolute directory containing `qdagenpy.py`."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def ensure_dir(path):
    """Create directory and parent directories if they do not exist."""
    if path and not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)


def read_text_file(path):
    """Read a UTF-8 text file cleanly."""
    with open(path, "r", encoding="utf-8", errors="replace") as fp:
        return sanitize_text(fp.read())


def write_text_file(path, text):
    """Write a sanitized UTF-8 text file (creating parent directories if needed)."""
    parent = os.path.dirname(path)
    if parent:
        ensure_dir(parent)
    clean = sanitize_text(text)
    with open(path, "w", encoding="utf-8", errors="ignore", newline="") as fp:
        fp.write(clean)


def append_text_file(path, text):
    """Append sanitized UTF-8 text to a file (creating parent directories if needed)."""
    parent = os.path.dirname(path)
    if parent:
        ensure_dir(parent)
    clean = sanitize_text(text)
    with open(path, "a", encoding="utf-8", errors="ignore", newline="") as fp:
        fp.write(clean)


def confine_path(root_dir, rel_path):
    """
    Confine a relative path strictly inside `root_dir` on both Windows and POSIX.
    Blocks absolute paths, drive prefixes, `..` traversal, and symlink escapes.
    Returns (abs_path, None) on success or (None, error_message) on failure.
    """
    if not os.path.isdir(root_dir):
        return None, "Root directory '{}' does not exist.".format(root_dir)

    root_real = os.path.realpath(root_dir)

    if not rel_path or rel_path.strip() in ("", "."):
        return root_real, None

    normalized = sanitize_text(rel_path).replace("\\", "/")

    # Reject absolute paths and Windows drive letters (e.g. C:/...)
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        return None, "Absolute paths are forbidden; use a path relative to root."

    parts = []
    for seg in normalized.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            return None, "Path traversal ('..') is forbidden."
        parts.append(seg)

    if not parts:
        return root_real, None

    candidate = os.path.join(root_real, *parts)

    probe = os.path.realpath(candidate) if os.path.exists(candidate) else os.path.join(
        os.path.realpath(os.path.dirname(candidate)),
        os.path.basename(candidate)
    )

    try:
        common = os.path.commonpath([
            os.path.normcase(root_real),
            os.path.normcase(probe),
        ])
    except ValueError:
        return None, "Path escapes sandbox root (different drive/mount)."

    if common != os.path.normcase(root_real):
        return None, "Symlink or path escape outside sandbox root is forbidden."

    return candidate, None


# =============================================================================
#  Section 2: Exact 0-Based Unicode Text Position Analysis Helpers
# =============================================================================

def format_text_with_line_positions(text, line_from=0, line_to=0):
    """
    Format text with 1-based line numbers and exact 0-based Unicode character
    ranges [start..end) so the LLM can unambiguously address lines and code.
    """
    text = sanitize_text(text)
    total_chars = len(text)
    byte_len = len(text.encode("utf-8", errors="ignore"))
    raw_lines = text.splitlines(True)
    total_lines = len(raw_lines)

    out = [
        "Total Unicode chars: {} | Total UTF-8 bytes: {} | Total lines: {}".format(
            total_chars, byte_len, total_lines
        ),
        "Indexing rule: 0-based Unicode char offsets [start..end) (end exclusive; newline is counted in length).",
        "--- LINES ---",
    ]

    if total_chars == 0:
        out.append("(empty file)")
        return "\n".join(out)

    cpos = 0
    for idx, raw_line in enumerate(raw_lines, start=1):
        if raw_line.endswith("\r\n"):
            body = raw_line[:-2]
            nl_tag = " (+\\r\\n)"
        elif raw_line.endswith("\n"):
            body = raw_line[:-1]
            nl_tag = " (+\\n)"
        else:
            body = raw_line
            nl_tag = " (EOF)"

        c_start = cpos
        c_end = cpos + len(body)
        cpos += len(raw_line)

        if (line_from == 0 or idx >= line_from) and (line_to == 0 or idx <= line_to):
            out.append("L{} [{}..{}){}: {}".format(idx, c_start, c_end, nl_tag, body))

    return "\n".join(out)


def inspect_text_positions(text, mode="lines", start_pos=0, end_pos=0):
    """
    Inspect exact 0-based Unicode character ranges for:
      - lines
      - paragraphs
      - sentences
      - words
      - chars
    """
    text = sanitize_text(text)
    total_chars = len(text)
    if start_pos < 0:
        start_pos = 0
    if start_pos > total_chars:
        start_pos = total_chars
    if end_pos <= 0 or end_pos > total_chars:
        end_pos = total_chars
    if end_pos < start_pos:
        end_pos = start_pos

    header = "Mode: {} | File chars: {} | Inspected char slice: [{}..{})".format(
        mode, total_chars, start_pos, end_pos
    )

    if mode == "lines":
        return header + "\n" + format_text_with_line_positions(text, 0, 0)

    if mode == "paragraphs":
        out = [header, "--- PARAGRAPHS ---"]
        p_idx = 0
        for match in re.finditer(r"(?:[^\r\n]*\S[^\r\n]*(?:\r?\n|$))+", text):
            p_start = match.start()
            p_end = match.end()
            while p_end > p_start and text[p_end - 1] in ("\r", "\n"):
                p_end -= 1
            p_idx += 1
            if p_end > start_pos and p_start < end_pos:
                preview = text[p_start:p_end].replace("\r", "").replace("\n", " ")
                if len(preview) > 160:
                    preview = preview[:160] + "..."
                out.append("P{} [{}..{}): {}".format(p_idx, p_start, p_end, preview))
        return "\n".join(out)

    if mode == "sentences":
        out = [header, "--- SENTENCES ---"]
        sub = text[start_pos:end_pos]
        s_idx = 0
        for match in re.finditer(r"[^\s.!?\r\n][^.!?\r\n]*[.!?]?", sub):
            s_start = start_pos + match.start()
            s_end = start_pos + match.end()
            snippet = text[s_start:s_end].strip()
            if snippet:
                s_idx += 1
                out.append("S{} [{}..{}): {}".format(
                    s_idx, s_start, s_end, snippet.replace("\r", "").replace("\n", " ")
                ))
        return "\n".join(out)

    if mode == "words":
        out = [header, "--- WORDS ---"]
        sub = text[start_pos:end_pos]
        for w_idx, match in enumerate(re.finditer(r"\w+", sub), start=1):
            w_start = start_pos + match.start()
            w_end = start_pos + match.end()
            out.append("W{} [{}..{}): {}".format(w_idx, w_start, w_end, match.group(0)))
        return "\n".join(out)

    if mode == "chars":
        max_chars = 400
        out = [header, "--- CHARACTERS ---"]
        row = []
        emitted = 0
        for pos in range(start_pos, end_pos):
            if emitted >= max_chars:
                break
            ch = text[pos]
            if ch == "\n":
                rep = "'\\n'"
            elif ch == "\r":
                rep = "'\\r'"
            elif ch == "\t":
                rep = "'\\t'"
            else:
                rep = "'{}'".format(ch)
            row.append("{}: {}".format(pos, rep))
            emitted += 1
            if len(row) == 6:
                out.append("\t".join(row))
                row = []
        if row:
            out.append("\t".join(row))
        if start_pos + emitted < end_pos:
            out.append(
                "... truncated after {} chars; pass start_pos/end_pos to inspect further.".format(
                    max_chars
                )
            )
        return "\n".join(out)

    return header + "\nUnknown mode. Supported modes: lines, paragraphs, sentences, words, chars."


# =============================================================================
#  Section 3: Configuration File (`qdagenpy.conf`) with HTTP/HTTPS & API Examples
# =============================================================================

class QdConfig(object):
    """Holds LLM endpoint, TLS, API key, timeout, and reasoning settings."""

    def __init__(self):
        self.use_https = False
        self.tls_verify = True
        self.host = DEFAULT_LLM_HOST
        self.port = DEFAULT_LLM_PORT
        self.path = DEFAULT_LLM_PATH
        self.model = DEFAULT_LLM_MODEL
        self.api_key = ""
        self.api_key_header = ""
        self.timeout_sec = DEFAULT_HTTP_TIMEOUT_SEC
        self.reasoning_effort = DEFAULT_LLM_REASONING_EFFORT
        self.enable_thinking = DEFAULT_LLM_ENABLE_THINKING
        self.debug_raw = False


def parse_bool_val(val, default=False):
    """Parse common truthy/falsy configuration strings."""
    s = val.strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    try:
        return int(s) != 0
    except ValueError:
        return default


def ensure_default_qd_config(conf_path):
    """Create default `qdagenpy.conf` with local HTTP and cloud HTTPS/API examples."""
    if os.path.isfile(conf_path):
        return
    default_conf = (
        "# =====================================================================\n"
        "#  qdagenpy LLM Connection Configuration (qdagenpy.conf)\n"
        "# =====================================================================\n"
        "# Supports:\n"
        "#  - Local OpenAI-compatible HTTP servers (LM Studio, llama.cpp, vLLM)\n"
        "#  - Remote / Cloud HTTPS OpenAI-compatible APIs with Bearer API key\n"
        "#\n"
        "# --- Active Configuration (Default: Local LM Studio over HTTP) ---\n"
        "use_https = 0\n"
        "tls_verify = 1\n"
        "host = {host}\n"
        "port = {port}\n"
        "path = {path}\n"
        "model = {model}\n"
        "api_key =\n"
        "# Optional custom API key header (leave empty for 'Authorization: Bearer <api_key>'):\n"
        "# api_key_header = x-api-key\n\n"
        "# Socket read/write timeout in seconds (0 = unlimited wait for long reasoning models):\n"
        "timeout_sec = 0\n\n"
        "# Reasoning / thinking controls:\n"
        "#   enable_thinking:  1 (send chat_template_kwargs.enable_thinking=true), 0 (false), -1 (omit)\n"
        "#                     NOTE: Set enable_thinking = -1 for cloud APIs like OpenAI / Polza.ai!\n"
        "#   reasoning_effort: low, medium, high, none, or off (omit field)\n"
        "#   debug_raw:        1 to print raw JSON responses from the server to stderr\n"
        "enable_thinking = 1\n"
        "reasoning_effort = {effort}\n"
        "debug_raw = 0\n\n"
        "# =====================================================================\n"
        "#  EXAMPLE 1: Polza.ai + DeepSeek V4.1 Flash (HTTPS + Bearer API Key)\n"
        "# =====================================================================\n"
        "# use_https = 1\n"
        "# tls_verify = 1\n"
        "# host = polza.ai\n"
        "# port = 443\n"
        "# path = /api/v1/chat/completions\n"
        "# model = deepseek/deepseek-v4.1-flash\n"
        "# # Optional reasoning alias: deepseek/deepseek-v4.1-flash@reasoning_effort=medium\n"
        "# api_key = REPLACE_WITH_POLZA_AI_KEY\n"
        "# enable_thinking = -1\n"
        "# reasoning_effort = off\n\n"
        "# =====================================================================\n"
        "#  EXAMPLE 2: OpenAI Cloud API over HTTPS\n"
        "# =====================================================================\n"
        "# use_https = 1\n"
        "# tls_verify = 1\n"
        "# host = api.openai.com\n"
        "# port = 443\n"
        "# path = /v1/chat/completions\n"
        "# model = gpt-4o-mini\n"
        "# api_key = sk-proj-REPLACE_WITH_YOUR_KEY\n"
        "# enable_thinking = -1\n"
        "# reasoning_effort = off\n\n"
        "# =====================================================================\n"
        "#  EXAMPLE 3: Local vLLM / llama.cpp Server with API Key & Self-Signed HTTPS\n"
        "# =====================================================================\n"
        "# use_https = 1\n"
        "# tls_verify = 0\n"
        "# host = 192.168.1.42\n"
        "# port = 8443\n"
        "# path = /v1/chat/completions\n"
        "# model = qwen3-32b\n"
        "# api_key = my-local-secret-token\n"
        "# enable_thinking = 1\n"
        "# reasoning_effort = medium\n"
    ).format(
        host=DEFAULT_LLM_HOST,
        port=DEFAULT_LLM_PORT,
        path=DEFAULT_LLM_PATH,
        model=DEFAULT_LLM_MODEL,
        effort=DEFAULT_LLM_REASONING_EFFORT,
    )
    write_text_file(conf_path, default_conf)


def normalize_host_config(cfg, port_explicit, https_explicit):
    """
    Gracefully strip accidental `https://` or `http://`, `:port`, and `/path`
    if the user pasted a full URL into `host`.
    """
    h = cfg.host.strip()
    saw_https = False
    saw_http = False

    if h.lower().startswith("https://"):
        h = h[8:]
        cfg.use_https = True
        saw_https = True
    elif h.lower().startswith("http://"):
        h = h[7:]
        if not https_explicit:
            cfg.use_https = False
        saw_http = True

    if "/" in h:
        host_part, rest = h.split("/", 1)
        h = host_part
        if rest:
            cfg.path = "/" + rest

    embedded_port = False
    if not h.startswith("[") and ":" in h:
        host_part, port_part = h.rsplit(":", 1)
        if port_part.isdigit():
            h = host_part
            cfg.port = int(port_part)
            embedded_port = True

    cfg.host = h

    if not port_explicit and not embedded_port:
        if cfg.use_https or saw_https:
            cfg.port = 443
        elif saw_http:
            cfg.port = 80


def load_qd_config(conf_path):
    """Parse `qdagenpy.conf` into a QdConfig instance."""
    cfg = QdConfig()
    if not os.path.isfile(conf_path):
        return cfg

    port_explicit = False
    https_explicit = False

    for raw_line in read_text_file(conf_path).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
            v = v[1:-1]

        if k == "host" and v:
            cfg.host = v
        elif k == "port" and v:
            try:
                cfg.port = int(v)
                port_explicit = True
            except ValueError:
                pass
        elif k == "path" and v:
            cfg.path = v if v.startswith("/") else "/" + v
        elif k == "model" and v:
            cfg.model = v
        elif k == "use_https" and v:
            cfg.use_https = parse_bool_val(v, False)
            https_explicit = True
        elif k == "tls_verify" and v:
            cfg.tls_verify = parse_bool_val(v, True)
        elif k == "api_key":
            cfg.api_key = v
        elif k == "api_key_header":
            cfg.api_key_header = v
        elif k == "timeout_sec" and v:
            try:
                cfg.timeout_sec = max(0, int(v))
            except ValueError:
                pass
        elif k == "reasoning_effort" and v:
            cfg.reasoning_effort = v
        elif k == "enable_thinking" and v:
            low = v.lower()
            if low in ("true", "yes"):
                cfg.enable_thinking = 1
            elif low in ("false", "no"):
                cfg.enable_thinking = 0
            else:
                try:
                    cfg.enable_thinking = int(v)
                except ValueError:
                    pass
        elif k == "debug_raw" and v:
            cfg.debug_raw = parse_bool_val(v, False)

    normalize_host_config(cfg, port_explicit, https_explicit)
    return cfg


# =============================================================================
#  Section 4: HTTP/1.1 & HTTPS Client (Built-in `http.client` + `ssl`)
# =============================================================================

def http_post_json(cfg, payload_dict):
    """
    Send a JSON POST request over HTTP/1.1 or HTTPS using only Python's
    standard library `http.client` and `ssl`.
    Uses recursive sanitization and RFC 8259 ASCII JSON escaping so lone
    surrogates can never trigger UnicodeEncodeError.
    Returns (ok, status_code, response_text, error_message).
    """
    clean_payload = sanitize_obj(payload_dict)
    body_bytes = json.dumps(clean_payload, ensure_ascii=True).encode("utf-8")
    timeout = float(cfg.timeout_sec) if cfg.timeout_sec > 0 else None

    headers = {
        "User-Agent": "qdagenpy/1.0",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Connection": "close",
    }
    if cfg.api_key:
        if cfg.api_key_header:
            headers[cfg.api_key_header] = cfg.api_key
        else:
            headers["Authorization"] = "Bearer " + cfg.api_key

    conn = None
    try:
        if cfg.use_https:
            if cfg.tls_verify:
                ssl_ctx = ssl.create_default_context()
            else:
                ssl_ctx = ssl._create_unverified_context()
            conn = http.client.HTTPSConnection(
                cfg.host, cfg.port, timeout=timeout, context=ssl_ctx
            )
        else:
            conn = http.client.HTTPConnection(cfg.host, cfg.port, timeout=timeout)

        conn.request("POST", cfg.path, body=body_bytes, headers=headers)
        resp = conn.getresponse()
        raw_bytes = resp.read()
        resp_text = sanitize_text(raw_bytes.decode("utf-8", errors="replace"))
        return True, resp.status, resp_text, None

    except ssl.SSLError as exc:
        return False, 0, "", "TLS/SSL error: {}".format(exc)
    except Exception as exc:
        return False, 0, "", "Connection error ({}:{}): {}".format(cfg.host, cfg.port, exc)
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


# =============================================================================
#  Section 5: Base MCP Server & Built-in MCP Servers (In-Process, Pure Python)
# =============================================================================

def make_tool_schema(server_name, tool_name, description, parameters):
    """Build an OpenAI-compatible function tool schema with `<server>__<tool>` naming."""
    return {
        "type": "function",
        "function": {
            "name": "{}__{}".format(server_name, tool_name),
            "description": description,
            "parameters": parameters,
        },
    }


class BaseMcpServer(object):
    """Base class for all in-process MCP servers managed by `McpRouter`."""

    target_is_dir = False

    def __init__(self, name, handler, target_abs, base_dir, description):
        self.name = name
        self.handler = handler
        self.target_abs = target_abs
        self.base_dir = base_dir
        self.description = description

    @staticmethod
    def _as_int(val, default=None):
        """Coerce a JSON value to int, returning `default` when impossible."""
        if isinstance(val, bool):
            return default
        if isinstance(val, int):
            return val
        if isinstance(val, float):
            return int(val)
        if isinstance(val, str):
            try:
                return int(val.strip())
            except ValueError:
                return default
        return default

    def get_tools_schema(self):
        """Return a list of OpenAI-compatible tool schema dicts."""
        return []

    def get_usage_guide(self):
        """Return a concise use-case guide injected into the system prompt."""
        return "- `{}`: {}".format(self.name, self.description)

    def call_tool(self, tool_name, arguments):
        """Execute `tool_name` with dict `arguments`; return (ok_bool, result_str)."""
        return False, "Error: tool '{}' is not implemented.".format(tool_name)


# -----------------------------------------------------------------------------
#  MCP Server 1: Persistent Single-File Memory (`memory`)
# -----------------------------------------------------------------------------

class MemoryMcpServer(BaseMcpServer):
    """Stores short user-requested facts in a single persistent file (`memory.txt`)."""

    target_is_dir = False

    def get_usage_guide(self):
        return (
            "- `{name}` (`memory.txt`): ONLY for short personal facts, preferences, and reminders "
            "that the user asks you to remember or forget (e.g., favorite things, name, rules). "
            "Do NOT store large documents or project files here — use `datastorage` or `workspace`."
        ).format(name=self.name)

    def get_tools_schema(self):
        return [
            make_tool_schema(
                self.name,
                "remember",
                "USE CASE: Save a short personal fact or user preference into memory.txt when the user asks you to remember it.",
                {
                    "type": "object",
                    "properties": {
                        "fact": {
                            "type": "string",
                            "description": "Concise single-line fact to store permanently.",
                        }
                    },
                    "required": ["fact"],
                },
            ),
            make_tool_schema(
                self.name,
                "forget",
                "USE CASE: Delete a previously remembered fact from memory.txt by numeric ID or substring match.",
                {
                    "type": "object",
                    "properties": {
                        "id": {
                            "type": "integer",
                            "description": "Numeric ID of the memory entry to remove.",
                        },
                        "query": {
                            "type": "string",
                            "description": "Case-insensitive substring matching entries to remove.",
                        },
                    },
                },
            ),
            make_tool_schema(
                self.name,
                "list_memories",
                "USE CASE: Read all facts currently stored in memory.txt (with their IDs).",
                {"type": "object", "properties": {}},
            ),
        ]

    def call_tool(self, tool_name, arguments):
        args = arguments if isinstance(arguments, dict) else {}

        if tool_name == "list_memories":
            try:
                content = read_text_file(self.target_abs)
            except OSError as exc:
                return False, "Error reading memory file: {}".format(exc)
            if not content.strip():
                return True, "Memory file is currently empty."
            return True, "Stored memories:\n" + content

        if tool_name == "remember":
            fact = args.get("fact")
            if not isinstance(fact, str) or not fact.strip():
                return False, "Error: required string argument 'fact' is missing or empty."

            max_id = 0
            if os.path.isfile(self.target_abs):
                for line in read_text_file(self.target_abs).splitlines():
                    m = re.match(r"^\[(\d+)\]", line)
                    if m:
                        max_id = max(max_id, int(m.group(1)))

            new_id = max_id + 1
            clean_fact = sanitize_text(fact).replace("\r", " ").replace("\n", " ").strip()
            try:
                append_text_file(self.target_abs, "[{}] {}\n".format(new_id, clean_fact))
            except OSError as exc:
                return False, "Error writing memory file: {}".format(exc)
            return True, "Remembered fact #{}: {}".format(new_id, clean_fact)

        if tool_name == "forget":
            target_id = args.get("id")
            if isinstance(target_id, str) and target_id.isdigit():
                target_id = int(target_id)
            elif not isinstance(target_id, int):
                target_id = None

            query = args.get("query")
            if not isinstance(query, str):
                query = ""
            query = sanitize_text(query).strip()

            if target_id is None and not query:
                return False, "Error: provide either numeric 'id' or substring 'query' to forget."

            try:
                lines = read_text_file(self.target_abs).splitlines()
            except OSError as exc:
                return False, "Error reading memory file: {}".format(exc)

            kept = []
            removed = []
            for line in lines:
                if not line.strip():
                    continue
                matched = False
                if target_id is not None:
                    m = re.match(r"^\[(\d+)\]", line)
                    if m and int(m.group(1)) == target_id:
                        matched = True
                if not matched and query and (query.lower() in line.lower()):
                    matched = True
                if matched:
                    removed.append(line)
                else:
                    kept.append(line)

            if not removed:
                return True, "No matching memory entries found to forget."

            try:
                new_body = ("\n".join(kept) + "\n") if kept else ""
                write_text_file(self.target_abs, new_body)
            except OSError as exc:
                return False, "Error updating memory file: {}".format(exc)

            return True, "Forgot {} memory entry(ies):\n{}".format(
                len(removed), "\n".join(removed)
            )

        return False, "Error: unknown memory tool '{}'.".format(tool_name)


# -----------------------------------------------------------------------------
#  Shared Sandboxed File Operations Base (Used by `workspace` & `scripts`)
# -----------------------------------------------------------------------------

class SandboxedFsMcpServer(BaseMcpServer):
    """Reusable sandboxed UTF-8 file and directory manipulation server."""

    target_is_dir = True
    area_label = "workspace/"
    use_case_hint = "Use directly for working files and folders inside workspace/ — never use scripts for this."
    read_tool_name = "read_file"
    inspect_tool_name = "inspect_text"
    append_tool_name = "append_file"
    delete_tool_name = "delete_file"
    make_executable = False

    def _common_fs_schemas(self):
        area = self.area_label
        hint = self.use_case_hint
        return [
            make_tool_schema(
                self.name, "create_dir",
                "Create a folder (and any missing parent folders) inside {}. {}".format(area, hint),
                {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative directory path (e.g. 'project/src')."}
                    },
                    "required": ["path"],
                },
            ),
            make_tool_schema(
                self.name, "create_file",
                "Create a new UTF-8 text file inside {} (auto-creates missing parent folders; fails if file already exists). {}".format(area, hint),
                {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path (e.g. 'notes/draft.txt')."},
                        "content": {"type": "string", "description": "Optional initial UTF-8 content."},
                    },
                    "required": ["path"],
                },
            ),
            make_tool_schema(
                self.name, "list_dir",
                "List immediate files and subfolders of a single directory inside {}. {}".format(area, hint),
                {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Relative directory path (empty or '.' for root).",
                        }
                    },
                },
            ),
            make_tool_schema(
                self.name, "list_tree",
                "Recursively list the ENTIRE folder & file tree inside {} in one call. {}".format(area, hint),
                {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Optional relative root path (default '.').",
                        }
                    },
                },
            ),
            make_tool_schema(
                self.name, self.read_tool_name,
                "Read a UTF-8 text file in {} with 1-based line numbers and exact 0-based [start..end) char offsets for editing. {}".format(area, hint),
                {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path."},
                        "line_from": {"type": "integer", "description": "Optional starting 1-based line number."},
                        "line_to": {"type": "integer", "description": "Optional ending 1-based line number."},
                    },
                    "required": ["path"],
                },
            ),
            make_tool_schema(
                self.name, self.inspect_tool_name,
                "Get exact 0-based char offsets for lines, paragraphs, sentences, words, or chars in a file inside {} before editing.".format(area),
                {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path."},
                        "mode": {
                            "type": "string",
                            "enum": ["lines", "paragraphs", "sentences", "words", "chars"],
                            "description": "Structural unit to index.",
                        },
                        "start_pos": {"type": "integer", "description": "Optional start char offset."},
                        "end_pos": {"type": "integer", "description": "Optional end char offset."},
                    },
                    "required": ["path", "mode"],
                },
            ),
            make_tool_schema(
                self.name, "find_text",
                "Find exact [start..end) char offsets of all occurrences of a substring in a file inside {}.".format(area),
                {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path."},
                        "query": {"type": "string", "description": "Exact substring to locate."},
                    },
                    "required": ["path", "query"],
                },
            ),
            make_tool_schema(
                self.name, self.append_tool_name,
                "Append UTF-8 text to the end of a file inside {} (auto-creates file and parent folders if missing).".format(area),
                {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path."},
                        "text": {"type": "string", "description": "Text to append."},
                    },
                    "required": ["path", "text"],
                },
            ),
            make_tool_schema(
                self.name, "copy_with_insert",
                "Edit/copy a text file in {} by inserting text at 0-based char index 'pos'. Set dst=src to edit in place.".format(area),
                {
                    "type": "object",
                    "properties": {
                        "src": {"type": "string", "description": "Source relative path."},
                        "dst": {"type": "string", "description": "Destination relative path (may equal src)."},
                        "pos": {"type": "integer", "description": "0-based char index for insertion."},
                        "text": {"type": "string", "description": "UTF-8 text to insert."},
                    },
                    "required": ["src", "dst", "pos", "text"],
                },
            ),
            make_tool_schema(
                self.name, "copy_with_delete",
                "Edit/copy a text file in {} by deleting char range [start_pos, end_pos). Set dst=src to edit in place.".format(area),
                {
                    "type": "object",
                    "properties": {
                        "src": {"type": "string", "description": "Source relative path."},
                        "dst": {"type": "string", "description": "Destination relative path (may equal src)."},
                        "start_pos": {"type": "integer", "description": "0-based inclusive start char index."},
                        "end_pos": {"type": "integer", "description": "0-based exclusive end char index."},
                    },
                    "required": ["src", "dst", "start_pos", "end_pos"],
                },
            ),
            make_tool_schema(
                self.name, "copy_with_replace",
                "Edit/copy a text file in {} by replacing char range [start_pos, end_pos) with new text. Set dst=src to edit in place.".format(area),
                {
                    "type": "object",
                    "properties": {
                        "src": {"type": "string", "description": "Source relative path."},
                        "dst": {"type": "string", "description": "Destination relative path (may equal src)."},
                        "start_pos": {"type": "integer", "description": "0-based inclusive start char index."},
                        "end_pos": {"type": "integer", "description": "0-based exclusive end char index."},
                        "text": {"type": "string", "description": "Replacement UTF-8 text."},
                    },
                    "required": ["src", "dst", "start_pos", "end_pos", "text"],
                },
            ),
            make_tool_schema(
                self.name, "rename_file",
                "Rename or move a file inside {} (auto-creates destination parent folders; does not overwrite existing files).".format(area),
                {
                    "type": "object",
                    "properties": {
                        "src": {"type": "string", "description": "Current relative file path."},
                        "dst": {"type": "string", "description": "New relative file path."},
                    },
                    "required": ["src", "dst"],
                },
            ),
            make_tool_schema(
                self.name, self.delete_tool_name,
                "Delete a regular file inside {}.".format(area),
                {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path to delete."}
                    },
                    "required": ["path"],
                },
            ),
        ]

    def _maybe_chmod_exec(self, abs_path):
        if self.make_executable and os.name != "nt":
            try:
                os.chmod(abs_path, 0o755)
            except OSError:
                pass

    def _handle_common_fs_tool(self, tool, args):
        """Returns (handled_bool, ok_bool, result_str)."""
        if tool == "create_dir":
            rel = args.get("path")
            if not isinstance(rel, str) or not rel.strip():
                return True, False, "Error: required argument 'path' is missing."
            abs_p, err = confine_path(self.target_abs, rel)
            if err:
                return True, False, err
            if os.path.isdir(abs_p):
                return True, True, "Directory '{}' already exists.".format(rel)
            try:
                os.makedirs(abs_p, exist_ok=True)
            except OSError as exc:
                return True, False, "Error creating directory '{}': {}".format(rel, exc)
            return True, True, "Created directory '{}'.".format(rel)

        if tool == "create_file":
            rel = args.get("path")
            content = args.get("content", "")
            if not isinstance(rel, str) or not rel.strip():
                return True, False, "Error: required argument 'path' is missing."
            if not isinstance(content, str):
                content = str(content)
            content = sanitize_text(content)
            abs_p, err = confine_path(self.target_abs, rel)
            if err:
                return True, False, err
            if os.path.exists(abs_p):
                return True, False, (
                    "File '{}' already exists (not overwritten). "
                    "Use append or copy_with_* tools to edit."
                ).format(rel)
            try:
                write_text_file(abs_p, content)
                self._maybe_chmod_exec(abs_p)
            except OSError as exc:
                return True, False, "Error creating file '{}': {}".format(rel, exc)
            return True, True, "Created file '{}' ({} chars, {} UTF-8 bytes).".format(
                rel, len(content), len(content.encode("utf-8", errors="ignore"))
            )

        if tool == "list_dir":
            rel = args.get("path", ".")
            if not isinstance(rel, str):
                rel = "."
            abs_p, err = confine_path(self.target_abs, rel)
            if err:
                return True, False, err
            if not os.path.isdir(abs_p):
                return True, False, "Error: directory '{}' does not exist.".format(rel)
            try:
                names = sorted(os.listdir(abs_p))
            except OSError as exc:
                return True, False, "Cannot list directory '{}': {}".format(rel, exc)
            lines = ["Directory listing of '{}':".format(rel or ".")]
            if not names:
                lines.append("(empty directory)")
            for name in names:
                full = os.path.join(abs_p, name)
                disp = sanitize_text(name)
                if os.path.isdir(full):
                    lines.append("[DIR]  {}/".format(disp))
                else:
                    try:
                        sz = os.path.getsize(full)
                    except OSError:
                        sz = 0
                    lines.append("[FILE] {} ({} bytes)".format(disp, sz))
            return True, True, "\n".join(lines)

        if tool == "list_tree":
            rel = args.get("path", ".")
            if not isinstance(rel, str):
                rel = "."
            abs_p, err = confine_path(self.target_abs, rel)
            if err:
                return True, False, err
            if not os.path.isdir(abs_p):
                return True, False, "Error: directory '{}' does not exist.".format(rel)
            lines = ["Directory tree of '{}':".format(rel or ".")]
            base_prefix = "" if rel in ("", ".") else rel.replace("\\", "/").strip("/")

            def walk_rec(cur_abs, cur_rel, depth):
                if depth > 32:
                    lines.append("  " * depth + "(max depth reached)")
                    return
                try:
                    entries = sorted(os.listdir(cur_abs))
                except OSError:
                    return
                for name in entries:
                    full = os.path.join(cur_abs, name)
                    disp_name = sanitize_text(name)
                    child_rel = "{}/{}".format(cur_rel, disp_name) if cur_rel else disp_name
                    indent = "  " * depth
                    if os.path.isdir(full) and not os.path.islink(full):
                        lines.append("{}[DIR]  {}/".format(indent, child_rel))
                        walk_rec(full, child_rel, depth + 1)
                    else:
                        try:
                            sz = os.path.getsize(full)
                        except OSError:
                            sz = 0
                        lines.append("{}[FILE] {} ({} bytes)".format(indent, child_rel, sz))

            walk_rec(abs_p, base_prefix, 0)
            if len(lines) == 1:
                lines.append("(empty directory tree)")
            return True, True, "\n".join(lines)

        if tool in ("read_file", "read_script"):
            rel = args.get("path")
            if not isinstance(rel, str) or not rel.strip():
                return True, False, "Error: required argument 'path' is missing."
            line_from = self._as_int(args.get("line_from"), 0) or 0
            line_to = self._as_int(args.get("line_to"), 0) or 0
            abs_p, err = confine_path(self.target_abs, rel)
            if err:
                return True, False, err
            if not os.path.isfile(abs_p):
                return True, False, "Error: file '{}' does not exist.".format(rel)
            try:
                content = read_text_file(abs_p)
            except OSError as exc:
                return True, False, "Error reading '{}': {}".format(rel, exc)
            return True, True, "File: {}\n{}".format(
                rel, format_text_with_line_positions(content, line_from, line_to)
            )

        if tool in ("inspect_text", "inspect_script"):
            rel = args.get("path")
            mode = args.get("mode", "lines")
            if not isinstance(rel, str) or not rel.strip():
                return True, False, "Error: required argument 'path' is missing."
            if not isinstance(mode, str) or not mode.strip():
                mode = "lines"
            s_pos = self._as_int(args.get("start_pos"), 0) or 0
            e_pos = self._as_int(args.get("end_pos"), 0) or 0
            abs_p, err = confine_path(self.target_abs, rel)
            if err:
                return True, False, err
            if not os.path.isfile(abs_p):
                return True, False, "Error: file '{}' does not exist.".format(rel)
            try:
                content = read_text_file(abs_p)
            except OSError as exc:
                return True, False, "Error reading '{}': {}".format(rel, exc)
            return True, True, inspect_text_positions(content, mode, s_pos, e_pos)

        if tool == "find_text":
            rel = args.get("path")
            query = args.get("query")
            if not isinstance(rel, str) or not rel.strip() or not isinstance(query, str) or not query:
                return True, False, "Error: required arguments 'path' and 'query' must be non-empty."
            abs_p, err = confine_path(self.target_abs, rel)
            if err:
                return True, False, err
            if not os.path.isfile(abs_p):
                return True, False, "Error: file '{}' does not exist.".format(rel)
            try:
                content = read_text_file(abs_p)
            except OSError as exc:
                return True, False, "Error reading '{}': {}".format(rel, exc)

            out = ['Matches for "{}" in \'{}\':'.format(query, rel)]
            pos = 0
            count = 0
            while True:
                idx = content.find(query, pos)
                if idx == -1:
                    break
                count += 1
                line_num = content.count("\n", 0, idx) + 1
                out.append("  #{}: line {}, chars [{}..{})".format(
                    count, line_num, idx, idx + len(query)
                ))
                pos = idx + len(query)
            if count == 0:
                out.append("  (no matches)")
            return True, True, "\n".join(out)

        if tool in ("append_file", "append_script"):
            rel = args.get("path")
            text = args.get("text")
            if not isinstance(rel, str) or not rel.strip() or not isinstance(text, str):
                return True, False, "Error: required arguments 'path' and 'text' are missing."
            text = sanitize_text(text)
            abs_p, err = confine_path(self.target_abs, rel)
            if err:
                return True, False, err
            try:
                append_text_file(abs_p, text)
                self._maybe_chmod_exec(abs_p)
            except OSError as exc:
                return True, False, "Error appending to '{}': {}".format(rel, exc)
            return True, True, "Appended {} chars ({} UTF-8 bytes) to '{}'.".format(
                len(text), len(text.encode("utf-8", errors="ignore")), rel
            )

        if tool == "copy_with_insert":
            src = args.get("src")
            dst = args.get("dst")
            text = args.get("text")
            pos = self._as_int(args.get("pos"), None)
            if not isinstance(src, str) or not isinstance(dst, str) or not isinstance(text, str) or pos is None or pos < 0:
                return True, False, "Error: required arguments 'src', 'dst', 'pos' (>=0), and 'text'."
            text = sanitize_text(text)
            abs_src, err1 = confine_path(self.target_abs, src)
            if err1:
                return True, False, err1
            abs_dst, err2 = confine_path(self.target_abs, dst)
            if err2:
                return True, False, err2
            if not os.path.isfile(abs_src):
                return True, False, "Error: source file '{}' does not exist.".format(src)
            try:
                content = read_text_file(abs_src)
            except OSError as exc:
                return True, False, "Error reading '{}': {}".format(src, exc)
            if pos > len(content):
                return True, False, "Error: pos {} out of range [0..{}].".format(pos, len(content))
            result_text = content[:pos] + text + content[pos:]
            try:
                write_text_file(abs_dst, result_text)
                self._maybe_chmod_exec(abs_dst)
            except OSError as exc:
                return True, False, "Error writing '{}': {}".format(dst, exc)
            return True, True, "Copied '{}' -> '{}' inserting {} chars at pos {}. New total: {} chars.".format(
                src, dst, len(text), pos, len(result_text)
            )

        if tool == "copy_with_delete":
            src = args.get("src")
            dst = args.get("dst")
            s_pos = self._as_int(args.get("start_pos"), None)
            e_pos = self._as_int(args.get("end_pos"), None)
            if not isinstance(src, str) or not isinstance(dst, str) or s_pos is None or e_pos is None or s_pos < 0 or e_pos < s_pos:
                return True, False, "Error: required arguments 'src', 'dst', 'start_pos' (>=0), 'end_pos' (>=start_pos)."
            abs_src, err1 = confine_path(self.target_abs, src)
            if err1:
                return True, False, err1
            abs_dst, err2 = confine_path(self.target_abs, dst)
            if err2:
                return True, False, err2
            if not os.path.isfile(abs_src):
                return True, False, "Error: source file '{}' does not exist.".format(src)
            try:
                content = read_text_file(abs_src)
            except OSError as exc:
                return True, False, "Error reading '{}': {}".format(src, exc)
            if e_pos > len(content):
                return True, False, "Error: end_pos {} exceeds file length {}.".format(e_pos, len(content))
            result_text = content[:s_pos] + content[e_pos:]
            try:
                write_text_file(abs_dst, result_text)
                self._maybe_chmod_exec(abs_dst)
            except OSError as exc:
                return True, False, "Error writing '{}': {}".format(dst, exc)
            return True, True, "Copied '{}' -> '{}' deleting [{}..{}) ({} chars). New total: {} chars.".format(
                src, dst, s_pos, e_pos, e_pos - s_pos, len(result_text)
            )

        if tool == "copy_with_replace":
            src = args.get("src")
            dst = args.get("dst")
            text = args.get("text")
            s_pos = self._as_int(args.get("start_pos"), None)
            e_pos = self._as_int(args.get("end_pos"), None)
            if (
                not isinstance(src, str) or not isinstance(dst, str)
                or not isinstance(text, str)
                or s_pos is None or e_pos is None or s_pos < 0 or e_pos < s_pos
            ):
                return True, False, "Error: required arguments 'src', 'dst', 'start_pos', 'end_pos', 'text'."
            text = sanitize_text(text)
            abs_src, err1 = confine_path(self.target_abs, src)
            if err1:
                return True, False, err1
            abs_dst, err2 = confine_path(self.target_abs, dst)
            if err2:
                return True, False, err2
            if not os.path.isfile(abs_src):
                return True, False, "Error: source file '{}' does not exist.".format(src)
            try:
                content = read_text_file(abs_src)
            except OSError as exc:
                return True, False, "Error reading '{}': {}".format(src, exc)
            if e_pos > len(content):
                return True, False, "Error: end_pos {} exceeds file length {}.".format(e_pos, len(content))
            result_text = content[:s_pos] + text + content[e_pos:]
            try:
                write_text_file(abs_dst, result_text)
                self._maybe_chmod_exec(abs_dst)
            except OSError as exc:
                return True, False, "Error writing '{}': {}".format(dst, exc)
            return True, True, "Copied '{}' -> '{}' replacing [{}..{}) with {} chars. New total: {} chars.".format(
                src, dst, s_pos, e_pos, len(text), len(result_text)
            )

        if tool == "rename_file":
            src = args.get("src")
            dst = args.get("dst")
            if not isinstance(src, str) or not src.strip() or not isinstance(dst, str) or not dst.strip():
                return True, False, "Error: required arguments 'src' and 'dst' are missing."
            abs_src, err1 = confine_path(self.target_abs, src)
            if err1:
                return True, False, err1
            abs_dst, err2 = confine_path(self.target_abs, dst)
            if err2:
                return True, False, err2
            if not os.path.isfile(abs_src):
                return True, False, "Error: source file '{}' does not exist.".format(src)
            if os.path.exists(abs_dst):
                return True, False, "Error: destination '{}' already exists.".format(dst)
            try:
                ensure_dir(os.path.dirname(abs_dst))
                os.rename(abs_src, abs_dst)
            except OSError as exc:
                return True, False, "Error moving '{}' -> '{}': {}".format(src, dst, exc)
            return True, True, "Renamed/moved '{}' -> '{}'.".format(src, dst)

        if tool in ("delete_file", "delete_script"):
            rel = args.get("path")
            if not isinstance(rel, str) or not rel.strip():
                return True, False, "Error: required argument 'path' is missing."
            abs_p, err = confine_path(self.target_abs, rel)
            if err:
                return True, False, err
            if not os.path.isfile(abs_p):
                return True, False, "Error: file '{}' does not exist or is not a regular file.".format(rel)
            try:
                os.remove(abs_p)
            except OSError as exc:
                return True, False, "Error deleting '{}': {}".format(rel, exc)
            return True, True, "Deleted file '{}'.".format(rel)

        return False, False, ""


# -----------------------------------------------------------------------------
#  MCP Server 2: Workspace Files Server (`workspace`)
# -----------------------------------------------------------------------------

class WorkspaceMcpServer(SandboxedFsMcpServer):
    """Primary sandboxed file & folder manager operating inside `workspace/`."""

    area_label = "workspace/"
    use_case_hint = "ALWAYS use this directly for files/folders in workspace/ (never write a script for file/folder management)."
    read_tool_name = "read_file"
    inspect_tool_name = "inspect_text"
    append_tool_name = "append_file"
    delete_tool_name = "delete_file"
    make_executable = False

    def get_usage_guide(self):
        return (
            "- `{name}` (`workspace/`): PRIMARY server for ALL working files, projects, code, "
            "drafts, and nested directories. You can completely rely on `{name}__*` tools to "
            "create folders, create/read/search/edit/rename/delete files directly. "
            "NEVER write or run a script in `scripts/` just to create folders or manipulate files in `workspace/`."
        ).format(name=self.name)

    def get_tools_schema(self):
        return self._common_fs_schemas()

    def call_tool(self, tool_name, arguments):
        args = arguments if isinstance(arguments, dict) else {}
        handled, ok, result = self._handle_common_fs_tool(tool_name, args)
        if handled:
            return ok, result
        return False, "Error: unknown workspace tool '{}'.".format(tool_name)


# -----------------------------------------------------------------------------
#  MCP Server 3: Scripts Server (`scripts`)
# -----------------------------------------------------------------------------

class ScriptsMcpServer(SandboxedFsMcpServer):
    """
    Script inspection, editing, shebang detection, and cross-platform execution
    server operating inside `scripts/`.
    """

    area_label = "scripts/"
    use_case_hint = (
        "ONLY for executable scripts in scripts/. Do NOT use scripts to create/read/edit/delete "
        "files or folders in workspace/, datastorage/, or skills/ — use their dedicated MCP servers."
    )
    read_tool_name = "read_script"
    inspect_tool_name = "inspect_script"
    append_tool_name = "append_script"
    delete_tool_name = "delete_script"
    make_executable = True

    def get_usage_guide(self):
        return (
            "- `{name}` (`scripts/`): ONLY for managing and executing actual computational or "
            "automation scripts (Python, Bash, Node.js, etc.) when code execution is genuinely "
            "needed (e.g., complex math, data transformation, external tooling). "
            "DO NOT create or run scripts to create folders or read/write/edit/delete files in "
            "`workspace/`, `datastorage/`, or `skills/` — those MCP servers already handle that directly. "
            "Always call `read_script` and `read_shebang` before `run_script`."
        ).format(name=self.name)

    def get_tools_schema(self):
        schemas = self._common_fs_schemas()
        schemas.append(
            make_tool_schema(
                self.name,
                "read_shebang",
                "Read the shebang (#!) line of a script in scripts/ to identify its interpreter and language before running it.",
                {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative script path inside scripts/."}
                    },
                    "required": ["path"],
                },
            )
        )
        schemas.append(
            make_tool_schema(
                self.name,
                "run_script",
                (
                    "Execute a computational/automation script from scripts/. "
                    "ALWAYS call read_script and read_shebang first. "
                    "NEVER use run_script to create folders or edit files in workspace/, datastorage/, or skills/ — "
                    "use workspace__*, datastorage__*, or skills__* tools directly instead."
                ),
                {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative script path inside scripts/."},
                        "args": {"type": "string", "description": "Optional CLI arguments string."},
                        "cwd": {
                            "type": "string",
                            "enum": ["workspace", "scripts"],
                            "description": "Working directory for execution (default: workspace).",
                        },
                        "timeout_sec": {
                            "type": "integer",
                            "description": "Timeout in seconds (1..120, default 30).",
                        },
                    },
                    "required": ["path"],
                },
            )
        )
        return schemas

    @staticmethod
    def _detect_language(interp):
        base = os.path.basename(interp).lower()
        if base.endswith(".exe"):
            base = base[:-4]
        if base.startswith("python"):
            return "Python ({})".format(base)
        if base == "bash":
            return "Bash shell"
        if base in ("sh", "dash"):
            return "POSIX Shell ({})".format(base)
        if base == "zsh":
            return "Zsh shell"
        if base in ("node", "nodejs"):
            return "JavaScript / Node.js"
        if base == "deno":
            return "TypeScript / JavaScript (Deno)"
        if base == "bun":
            return "TypeScript / JavaScript (Bun)"
        if base.startswith("ruby"):
            return "Ruby ({})".format(base)
        if base.startswith("perl"):
            return "Perl ({})".format(base)
        if base.startswith("php"):
            return "PHP ({})".format(base)
        if base.startswith("lua"):
            return "Lua ({})".format(base)
        if base in ("awk", "gawk"):
            return "AWK ({})".format(base)
        if base == "rscript":
            return "R"
        if base in ("pwsh", "powershell"):
            return "PowerShell"
        if base in ("cmd", "cmd.exe"):
            return "Windows Batch (cmd)"
        if base == "tclsh":
            return "Tcl"
        if base == "swift":
            return "Swift"
        return "Interpreter: {}".format(base)

    def _parse_shebang(self, abs_path):
        with open(abs_path, "r", encoding="utf-8", errors="replace") as fp:
            first_line = sanitize_text(fp.readline())

        first_line = first_line.rstrip("\r\n")
        info = {
            "has_shebang": False,
            "raw_line": first_line,
            "interpreter": "",
            "interp_arg": "",
            "effective_cmd": "",
            "language": "No shebang present",
        }
        if not first_line:
            info["language"] = "Unknown (empty file)"
            return info

        if first_line.startswith("#!"):
            info["has_shebang"] = True
            body = first_line[2:].strip()
            parts = body.split(None, 1)
            tok1 = parts[0] if parts else ""
            tok2 = parts[1].strip() if len(parts) > 1 else ""
            info["interpreter"] = tok1
            info["interp_arg"] = tok2

            if os.path.basename(tok1) == "env" and tok2:
                tokens = tok2.split()
                real_interp = ""
                for tok in tokens:
                    if not tok.startswith("-"):
                        real_interp = tok
                        break
                info["effective_cmd"] = real_interp or tok2
                info["language"] = self._detect_language(info["effective_cmd"])
            else:
                info["effective_cmd"] = tok1
                info["language"] = self._detect_language(tok1)

        return info

    def _resolve_command(self, abs_script, sb_info, user_args):
        """Build a cross-platform argv list to run the script on Windows, Linux, and macOS."""
        ext = os.path.splitext(abs_script)[1].lower()

        if os.name == "nt":
            if ext in (".bat", ".cmd"):
                return ["cmd.exe", "/c", abs_script] + user_args
            if ext == ".ps1":
                ps = shutil.which("pwsh") or shutil.which("powershell") or "powershell.exe"
                return [ps, "-ExecutionPolicy", "Bypass", "-File", abs_script] + user_args

            if sb_info["has_shebang"]:
                eff = os.path.basename(sb_info["effective_cmd"]).lower()
                if eff.startswith("python"):
                    return [sys.executable, abs_script] + user_args
                found = shutil.which(sb_info["effective_cmd"]) or shutil.which(eff)
                if found:
                    return [found, abs_script] + user_args

            if ext == ".py":
                return [sys.executable, abs_script] + user_args
            ext_map = {
                ".js": "node",
                ".rb": "ruby",
                ".pl": "perl",
                ".php": "php",
                ".lua": "lua",
                ".sh": "bash",
            }
            if ext in ext_map:
                found = shutil.which(ext_map[ext])
                if found:
                    return [found, abs_script] + user_args
            return None

        if sb_info["has_shebang"]:
            if os.access(abs_script, os.X_OK):
                return [abs_script] + user_args
            interp = sb_info["interpreter"]
            arg = sb_info["interp_arg"]
            if os.path.basename(interp) == "env" and arg:
                tokens = arg.split()
                if tokens and tokens[0].startswith("python") and not shutil.which(tokens[0]):
                    return [sys.executable, abs_script] + user_args
                return [interp] + tokens + [abs_script] + user_args
            if interp:
                cmd = [interp]
                if arg:
                    cmd.append(arg)
                cmd.append(abs_script)
                return cmd + user_args

        if os.access(abs_script, os.X_OK):
            return [abs_script] + user_args
        if ext == ".py":
            return [sys.executable, abs_script] + user_args
        return None

    def _run_script(self, rel_path, args_str, cwd_choice, timeout_sec):
        abs_script, err = confine_path(self.target_abs, rel_path)
        if err:
            return False, err
        if not os.path.isfile(abs_script):
            return False, "Error: script '{}' does not exist.".format(rel_path)

        try:
            sb_info = self._parse_shebang(abs_script)
        except OSError as exc:
            return False, "Error reading script '{}': {}".format(rel_path, exc)

        if cwd_choice == "scripts":
            work_dir = self.target_abs
        else:
            work_dir = os.path.join(self.base_dir, "workspace")
            ensure_dir(work_dir)

        try:
            user_args = shlex.split(args_str, posix=(os.name != "nt")) if args_str else []
        except ValueError as exc:
            return False, "Error parsing script arguments: {}".format(exc)

        cmd = self._resolve_command(abs_script, sb_info, user_args)
        if not cmd:
            return False, (
                "Error: could not determine interpreter for '{}'. "
                "Add a valid shebang (#!) or ensure the interpreter is on PATH."
            ).format(rel_path)

        try:
            proc = subprocess.run(
                cmd,
                cwd=work_dir,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout_sec,
            )
            output_bytes = proc.stdout[:256 * 1024] if proc.stdout else b""
            output_text = sanitize_text(output_bytes.decode("utf-8", errors="replace"))
            header = "Script '{}' exited with code {}.\n--- OUTPUT (stdout + stderr) ---\n".format(
                rel_path, proc.returncode
            )
            return True, header + (output_text if output_text else "(no output)\n")

        except subprocess.TimeoutExpired as exc:
            partial = exc.output[:256 * 1024] if exc.output else b""
            output_text = sanitize_text(partial.decode("utf-8", errors="replace"))
            header = (
                "Script '{}' timed out after {} seconds and was terminated.\n"
                "--- OUTPUT (stdout + stderr) ---\n"
            ).format(rel_path, timeout_sec)
            return False, header + (output_text if output_text else "(no output)\n")

        except OSError as exc:
            return False, "Failed to launch script '{}': {}".format(rel_path, exc)

    def call_tool(self, tool_name, arguments):
        args = arguments if isinstance(arguments, dict) else {}

        if tool_name == "read_shebang":
            rel = args.get("path")
            if not isinstance(rel, str) or not rel.strip():
                return False, "Error: required argument 'path' is missing."
            abs_p, err = confine_path(self.target_abs, rel)
            if err:
                return False, err
            if not os.path.isfile(abs_p):
                return False, "Error: script '{}' does not exist.".format(rel)
            try:
                info = self._parse_shebang(abs_p)
            except OSError as exc:
                return False, "Cannot open script '{}': {}".format(rel, exc)
            return True, (
                "Script: {path}\n"
                "Has shebang: {has_sb}\n"
                "First line: {raw}\n"
                "Interpreter: {interp}\n"
                "Interpreter arg: {arg}\n"
                "Detected language: {lang}"
            ).format(
                path=rel,
                has_sb="yes" if info["has_shebang"] else "no",
                raw=info["raw_line"],
                interp=info["interpreter"] or "(none)",
                arg=info["interp_arg"] or "(none)",
                lang=info["language"],
            )

        if tool_name == "run_script":
            rel = args.get("path")
            if not isinstance(rel, str) or not rel.strip():
                return False, "Error: required argument 'path' is missing."
            args_str = args.get("args", "")
            if not isinstance(args_str, str):
                args_str = str(args_str)
            cwd_choice = args.get("cwd", "workspace")
            t = self._as_int(args.get("timeout_sec"), SCRIPT_DEFAULT_TIMEOUT)
            if t is None:
                t = SCRIPT_DEFAULT_TIMEOUT
            t = max(1, min(SCRIPT_MAX_TIMEOUT, t))
            return self._run_script(rel, args_str, cwd_choice, t)

        handled, ok, result = self._handle_common_fs_tool(tool_name, args)
        if handled:
            return ok, result
        return False, "Error: unknown scripts tool '{}'.".format(tool_name)


# -----------------------------------------------------------------------------
#  MCP Servers 4 & 5: Topic-Folder Storage (`datastorage`) and Skills (`skills`)
# -----------------------------------------------------------------------------
#
#  Layout shared by both servers:
#
#    <root>/                      e.g. datastorage/  or  skills/
#      <topic>/                   one folder per topic (no nested subfolders)
#        note.txt                 only plain-text / Markdown files
#        plan.md
#      .backups/                  hidden backup area (never treated as a topic)
#        <topic>/
#          2026-12-25/
#            01/                  backup #1 of that date
#            02/                  backup #2 of that date
#
#  Key guarantees:
#   - Can create and rename topic subfolders directly (and write tools also
#     auto-create the topic subfolder when missing so work never stalls).
#   - Topic subfolders can NEVER be deleted through MCP tools; only files and
#     text fragments inside them can be created, edited, copied, renamed, or
#     deleted.

def _valid_topic_name(name):
    """A topic is exactly one folder name: no slashes, no leading dot."""
    if not isinstance(name, str):
        return False
    name = sanitize_text(name).strip()
    if not name or name.startswith("."):
        return False
    if "/" in name or "\\" in name or ":" in name:
        return False
    if name in (".", ".."):
        return False
    return True


def _valid_topic_file_name(name, allowed_exts=TOPIC_ALLOWED_EXTS):
    """A topic file is a single file name (no nested dirs) with .txt/.md extension."""
    if not isinstance(name, str):
        return False
    name = sanitize_text(name).strip()
    if not name or name.startswith("."):
        return False
    if "/" in name or "\\" in name or ":" in name:
        return False
    ext = os.path.splitext(name)[1].lower()
    return ext in allowed_exts


class TopicStorageMcpServer(BaseMcpServer):
    """
    Base class for self-sufficient topic-folder MCP servers (`datastorage` and `skills`).

    Layout: <root>/<topic>/<file>.txt|.md  plus  <root>/.backups/<topic>/<date>/<NN>/
    Topic folders can be created, listed, renamed, read, and backed up,
    but can NEVER be deleted.
    """

    target_is_dir = True
    area_label = "datastorage/"
    root_label = "datastorage"
    purpose_label = "structured user data & notes"
    backups_dirname = ".backups"
    allowed_exts = TOPIC_ALLOWED_EXTS
    supports_log_entry = False

    # ---------------- schema ----------------

    def get_tools_schema(self):
        area = self.area_label
        purpose = self.purpose_label
        schemas = [
            make_tool_schema(
                self.name, "create_topic",
                (
                    "Create a new topic subfolder inside {} for {}. "
                    "One folder per topic (no nested subfolders). Topic folders cannot be deleted. "
                    "Note: create_file/append_file also auto-create the topic folder if missing."
                ).format(area, purpose),
                {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string", "description": "Topic folder name (single segment, no slashes)."}
                    },
                    "required": ["topic"],
                },
            ),
            make_tool_schema(
                self.name, "rename_topic",
                "Rename an existing topic subfolder inside {} (also moves its backups; does NOT delete anything).".format(area),
                {
                    "type": "object",
                    "properties": {
                        "old_topic": {"type": "string", "description": "Current topic folder name."},
                        "new_topic": {"type": "string", "description": "New topic folder name."},
                    },
                    "required": ["old_topic", "new_topic"],
                },
            ),
            make_tool_schema(
                self.name, "list_topics",
                "List all topic subfolders inside {} with their file counts.".format(area),
                {"type": "object", "properties": {}},
            ),
            make_tool_schema(
                self.name, "list_files",
                "List all .txt/.md files inside one topic subfolder of {}.".format(area),
                {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string", "description": "Topic folder name."}
                    },
                    "required": ["topic"],
                },
            ),
            make_tool_schema(
                self.name, "list_tree",
                "List ALL topic subfolders AND all .txt/.md files inside {} in a single call (best first step to explore {}).".format(area, area),
                {"type": "object", "properties": {}},
            ),
            make_tool_schema(
                self.name, "read_topic",
                "Read ALL .txt/.md files of a topic folder at once (triggers an extra user y/n confirmation for bulk reading).".format(area),
                {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string", "description": "Topic folder name."}
                    },
                    "required": ["topic"],
                },
            ),
            make_tool_schema(
                self.name, "read_file",
                "Read one .txt/.md file inside a topic of {} with 1-based line numbers and exact 0-based [start..end) char offsets.".format(area),
                {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string", "description": "Topic folder name."},
                        "filename": {"type": "string", "description": "File name inside the topic (must end with .txt, .md, or .markdown)."},
                        "line_from": {"type": "integer", "description": "Optional starting 1-based line number."},
                        "line_to": {"type": "integer", "description": "Optional ending 1-based line number."},
                    },
                    "required": ["topic", "filename"],
                },
            ),
            make_tool_schema(
                self.name, "create_file",
                (
                    "Create a new .txt/.md file inside a topic subfolder of {} "
                    "(automatically creates the topic subfolder if it does not exist yet; refuses to overwrite an existing file). "
                    "Use this directly instead of scripts."
                ).format(area),
                {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string", "description": "Topic folder name (auto-created if missing)."},
                        "filename": {"type": "string", "description": "File name ending with .txt, .md, or .markdown."},
                        "content": {"type": "string", "description": "Optional initial UTF-8 content."},
                    },
                    "required": ["topic", "filename"],
                },
            ),
            make_tool_schema(
                self.name, "append_file",
                (
                    "Append UTF-8 text to the end of a .txt/.md file inside a topic of {} "
                    "(auto-creates the topic subfolder and file if they do not exist yet)."
                ).format(area),
                {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string", "description": "Topic folder name (auto-created if missing)."},
                        "filename": {"type": "string", "description": "File name ending with .txt, .md, or .markdown."},
                        "text": {"type": "string", "description": "Text to append."},
                    },
                    "required": ["topic", "filename", "text"],
                },
            ),
            make_tool_schema(
                self.name, "insert_text",
                "Insert text at 0-based character index 'pos' into an existing file inside a topic of {}.".format(area),
                {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string", "description": "Topic folder name."},
                        "filename": {"type": "string", "description": "File name inside the topic."},
                        "pos": {"type": "integer", "description": "0-based character index for insertion."},
                        "text": {"type": "string", "description": "Text to insert."},
                    },
                    "required": ["topic", "filename", "pos", "text"],
                },
            ),
            make_tool_schema(
                self.name, "delete_range",
                "Delete character range [start_pos, end_pos) from an existing file inside a topic of {}.".format(area),
                {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string", "description": "Topic folder name."},
                        "filename": {"type": "string", "description": "File name inside the topic."},
                        "start_pos": {"type": "integer", "description": "0-based inclusive start index."},
                        "end_pos": {"type": "integer", "description": "0-based exclusive end index."},
                    },
                    "required": ["topic", "filename", "start_pos", "end_pos"],
                },
            ),
            make_tool_schema(
                self.name, "replace_range",
                "Replace character range [start_pos, end_pos) with new text in an existing file inside a topic of {}.".format(area),
                {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string", "description": "Topic folder name."},
                        "filename": {"type": "string", "description": "File name inside the topic."},
                        "start_pos": {"type": "integer", "description": "0-based inclusive start index."},
                        "end_pos": {"type": "integer", "description": "0-based exclusive end index."},
                        "text": {"type": "string", "description": "Replacement text."},
                    },
                    "required": ["topic", "filename", "start_pos", "end_pos", "text"],
                },
            ),
            make_tool_schema(
                self.name, "rename_file",
                "Rename a .txt/.md file inside a topic folder of {}.".format(area),
                {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string", "description": "Topic folder name."},
                        "old_name": {"type": "string", "description": "Current file name."},
                        "new_name": {"type": "string", "description": "New file name (.txt/.md/.markdown)."},
                    },
                    "required": ["topic", "old_name", "new_name"],
                },
            ),
            make_tool_schema(
                self.name, "copy_file",
                "Copy a .txt/.md file within a topic or to another topic in {} (auto-creates destination topic if missing; never overwrites existing destination file).".format(area),
                {
                    "type": "object",
                    "properties": {
                        "src_topic": {"type": "string", "description": "Source topic folder name."},
                        "src_filename": {"type": "string", "description": "Source file name."},
                        "dst_topic": {"type": "string", "description": "Destination topic folder name (default: same as src_topic)."},
                        "dst_filename": {"type": "string", "description": "Destination file name (.txt/.md/.markdown)."},
                    },
                    "required": ["src_topic", "src_filename", "dst_filename"],
                },
            ),
            make_tool_schema(
                self.name, "delete_file",
                "Delete ONE file inside a topic folder of {} (the topic subfolder itself is NEVER deleted).".format(area),
                {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string", "description": "Topic folder name."},
                        "filename": {"type": "string", "description": "File name to delete."},
                    },
                    "required": ["topic", "filename"],
                },
            ),
            make_tool_schema(
                self.name, "find_text",
                "Find exact [start..end) character offsets matching a substring in a file inside {}.".format(area),
                {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string", "description": "Topic folder name."},
                        "filename": {"type": "string", "description": "File name inside the topic."},
                        "query": {"type": "string", "description": "Exact substring to locate."},
                    },
                    "required": ["topic", "filename", "query"],
                },
            ),
            make_tool_schema(
                self.name, "inspect_text",
                "Inspect exact 0-based char ranges for lines, paragraphs, sentences, words, or chars in a file inside {}.".format(area),
                {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string", "description": "Topic folder name."},
                        "filename": {"type": "string", "description": "File name inside the topic."},
                        "mode": {
                            "type": "string",
                            "enum": ["lines", "paragraphs", "sentences", "words", "chars"],
                            "description": "Structural unit to index.",
                        },
                        "start_pos": {"type": "integer", "description": "Optional start char offset."},
                        "end_pos": {"type": "integer", "description": "Optional end char offset."},
                    },
                    "required": ["topic", "filename", "mode"],
                },
            ),
            make_tool_schema(
                self.name, "backup_topic",
                "Create a dated, auto-numbered backup snapshot of a whole topic folder under {}/.backups/<topic>/<YYYY-MM-DD>/<NN>/.".format(area.rstrip("/")),
                {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string", "description": "Topic folder name."},
                        "date": {"type": "string", "description": "Optional backup date in YYYY-MM-DD format (default: today)."},
                    },
                    "required": ["topic"],
                },
            ),
            make_tool_schema(
                self.name, "list_backups",
                "List existing dated and numbered backups of a topic folder inside {}.".format(area),
                {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string", "description": "Topic folder name."}
                    },
                    "required": ["topic"],
                },
            ),
        ]

        if self.supports_log_entry:
            schemas.append(
                make_tool_schema(
                    self.name, "log_entry",
                    (
                        "USE CASE: Append a timestamped log entry describing what you did, solved, "
                        "or learned into a skill topic file (default: history.md). "
                        "Auto-creates the topic subfolder and file if missing."
                    ),
                    {
                        "type": "object",
                        "properties": {
                            "topic": {"type": "string", "description": "Skill topic folder name (auto-created if missing)."},
                            "text": {"type": "string", "description": "Concise description of the action or lesson learned."},
                            "filename": {"type": "string", "description": "Target .txt/.md file name (default: history.md)."},
                        },
                        "required": ["topic", "text"],
                    },
                )
            )

        return schemas

    # ---------------- path helpers ----------------

    def _topic_dir(self, topic):
        if not _valid_topic_name(topic):
            return None, "Error: invalid topic name '{}'. Use one folder name without slashes or leading dot.".format(topic)
        abs_p, err = confine_path(self.target_abs, topic.strip())
        if err:
            return None, err
        return abs_p, None

    def _existing_topic_dir(self, topic):
        abs_p, err = self._topic_dir(topic)
        if err:
            return None, err
        if not os.path.isdir(abs_p):
            return None, "Error: topic '{}' does not exist in {}.".format(topic, self.area_label)
        return abs_p, None

    def _ensure_topic_dir(self, topic):
        abs_p, err = self._topic_dir(topic)
        if err:
            return None, err
        if os.path.isfile(abs_p):
            return None, "Error: '{}' is a file, not a topic folder.".format(topic)
        try:
            ensure_dir(abs_p)
        except OSError as exc:
            return None, "Error creating topic folder '{}': {}".format(topic, exc)
        return abs_p, None

    def _file_path(self, topic, filename, auto_create_topic=False):
        if auto_create_topic:
            tdir, err = self._ensure_topic_dir(topic)
        else:
            tdir, err = self._existing_topic_dir(topic)
        if err:
            return None, err
        if not _valid_topic_file_name(filename, self.allowed_exts):
            return None, (
                "Error: invalid file name '{}'. Only flat text files with extensions {} "
                "are allowed inside a topic folder (no nested subfolders)."
            ).format(filename, ", ".join(self.allowed_exts))
        abs_p, err2 = confine_path(tdir, filename.strip())
        if err2:
            return None, err2
        return abs_p, None

    def _topic_files(self, tdir):
        try:
            entries = sorted(os.listdir(tdir))
        except OSError:
            return []
        return [n for n in entries
                if os.path.isfile(os.path.join(tdir, n))
                and _valid_topic_file_name(n, self.allowed_exts)]

    def _confirm_bulk_read(self, topic, files):
        """Extra explicit confirmation required before dumping a whole topic."""
        safe_print("")
        safe_print("Bulk read confirmation for topic '{}' in {}:".format(topic, self.area_label))
        for name in files:
            safe_print("  - {}".format(name))
        while True:
            ans = safe_input("Read ALL {} file(s) of this topic? (y/n): ".format(len(files)))
            if ans is None:
                safe_print("")
                return False
            trimmed = ans.strip().lower()
            if trimmed in ("y", "yes"):
                safe_print("")
                return True
            if trimmed in ("n", "no"):
                safe_print("")
                return False
            safe_print("Unrecognized answer. Please enter Latin 'y' or 'n'.")

    # ---------------- backup helpers ----------------

    def _do_backup(self, topic, date_str):
        tdir, err = self._existing_topic_dir(topic)
        if err:
            return False, err

        if not isinstance(date_str, str) or not date_str.strip():
            date_str = datetime.date.today().isoformat()
        else:
            date_str = date_str.strip()
            if not re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
                return False, "Error: date must be in YYYY-MM-DD format."

        date_dir = os.path.join(self.target_abs, self.backups_dirname, topic.strip(), date_str)
        try:
            ensure_dir(date_dir)
        except OSError as exc:
            return False, "Error creating backup directory: {}".format(exc)

        max_n = 0
        try:
            for name in os.listdir(date_dir):
                m = re.match(r"^(\d+)$", name)
                if m:
                    max_n = max(max_n, int(m.group(1)))
        except OSError as exc:
            return False, "Error scanning existing backups: {}".format(exc)

        n = max_n + 1
        dest_dir = os.path.join(date_dir, "{:02d}".format(n))
        try:
            ensure_dir(dest_dir)
        except OSError as exc:
            return False, "Error creating backup slot: {}".format(exc)

        copied = []
        for name in self._topic_files(tdir):
            try:
                shutil.copy2(os.path.join(tdir, name), os.path.join(dest_dir, name))
                copied.append(name)
            except OSError as exc:
                return False, "Error copying '{}': {}".format(name, exc)

        return True, (
            "Backup #{} of topic '{}' for {} created.\n"
            "Location: {}\n"
            "Files copied: {} ({})"
        ).format(
            n, topic, date_str, dest_dir, len(copied),
            ", ".join(copied) if copied else "none"
        )

    # ---------------- dispatch ----------------

    def call_tool(self, tool_name, arguments):
        args = arguments if isinstance(arguments, dict) else {}

        if tool_name == "create_topic":
            topic = args.get("topic")
            if not _valid_topic_name(topic):
                return False, "Error: invalid topic name '{}'. Use one folder name without slashes.".format(topic)
            abs_p, err = self._topic_dir(topic)
            if err:
                return False, err
            if os.path.isdir(abs_p):
                return True, "Topic '{}' already exists in {}.".format(topic, self.area_label)
            try:
                os.makedirs(abs_p, exist_ok=True)
            except OSError as exc:
                return False, "Error creating topic '{}': {}".format(topic, exc)
            return True, "Created topic folder '{}' in {}.".format(topic, self.area_label)

        if tool_name == "rename_topic":
            old_topic = args.get("old_topic")
            new_topic = args.get("new_topic")
            abs_old, err1 = self._existing_topic_dir(old_topic)
            if err1:
                return False, err1
            abs_new, err2 = self._topic_dir(new_topic)
            if err2:
                return False, err2
            if os.path.exists(abs_new):
                return False, "Error: target topic '{}' already exists in {}.".format(new_topic, self.area_label)
            try:
                os.rename(abs_old, abs_new)
            except OSError as exc:
                return False, "Error renaming topic '{}' -> '{}': {}".format(old_topic, new_topic, exc)
            # Keep backup history aligned with the renamed topic if possible
            old_bkp = os.path.join(self.target_abs, self.backups_dirname, old_topic.strip())
            new_bkp = os.path.join(self.target_abs, self.backups_dirname, new_topic.strip())
            if os.path.isdir(old_bkp) and not os.path.exists(new_bkp):
                try:
                    os.rename(old_bkp, new_bkp)
                except OSError:
                    pass
            return True, "Renamed topic '{}' -> '{}' in {}.".format(old_topic, new_topic, self.area_label)

        if tool_name == "list_topics":
            try:
                entries = sorted(os.listdir(self.target_abs))
            except OSError as exc:
                return False, "Cannot list {}: {}".format(self.area_label, exc)
            lines = ["Topics in {}:".format(self.area_label)]
            count = 0
            for name in entries:
                full = os.path.join(self.target_abs, name)
                if not os.path.isdir(full) or name.startswith("."):
                    continue
                count += 1
                lines.append("  - {} ({} file(s))".format(sanitize_text(name), len(self._topic_files(full))))
            if count == 0:
                lines.append("  (no topics yet; call create_topic or create_file directly)")
            return True, "\n".join(lines)

        if tool_name == "list_files":
            topic = args.get("topic")
            tdir, err = self._existing_topic_dir(topic)
            if err:
                return False, err
            try:
                entries = sorted(os.listdir(tdir))
            except OSError as exc:
                return False, "Cannot list topic '{}': {}".format(topic, exc)
            lines = ["Files in topic '{}' ({}):".format(topic, self.area_label)]
            n_files = 0
            for name in entries:
                full = os.path.join(tdir, name)
                disp = sanitize_text(name)
                if os.path.isdir(full):
                    lines.append("  [ignored subfolder] {}/".format(disp))
                    continue
                if not _valid_topic_file_name(name, self.allowed_exts):
                    lines.append("  [ignored non-text file] {}".format(disp))
                    continue
                n_files += 1
                try:
                    sz = os.path.getsize(full)
                except OSError:
                    sz = 0
                lines.append("  - {} ({} bytes)".format(disp, sz))
            if n_files == 0:
                lines.append("  (no text files yet; use create_file)")
            return True, "\n".join(lines)

        if tool_name == "list_tree":
            try:
                entries = sorted(os.listdir(self.target_abs))
            except OSError as exc:
                return False, "Cannot list {}: {}".format(self.area_label, exc)
            lines = ["Full topic tree of {}:".format(self.area_label)]
            topic_count = 0
            for name in entries:
                full = os.path.join(self.target_abs, name)
                if not os.path.isdir(full) or name.startswith("."):
                    continue
                topic_count += 1
                t_disp = sanitize_text(name)
                files = self._topic_files(full)
                lines.append("[TOPIC] {}/ ({} file(s))".format(t_disp, len(files)))
                for fname in files:
                    fpath = os.path.join(full, fname)
                    try:
                        sz = os.path.getsize(fpath)
                    except OSError:
                        sz = 0
                    lines.append("  [FILE] {} ({} bytes)".format(sanitize_text(fname), sz))
            if topic_count == 0:
                lines.append("  (no topics yet; call create_topic or create_file)")
            return True, "\n".join(lines)

        if tool_name == "read_topic":
            topic = args.get("topic")
            tdir, err = self._existing_topic_dir(topic)
            if err:
                return False, err
            files = self._topic_files(tdir)
            if not files:
                return True, "Topic '{}' contains no text files.".format(topic)
            if not self._confirm_bulk_read(topic, files):
                return False, "Bulk read of topic '{}' was not confirmed by the user.".format(topic)
            chunks = []
            for name in files:
                try:
                    body = read_text_file(os.path.join(tdir, name))
                except OSError as exc:
                    chunks.append("=== {} ===\n[read error: {}]".format(name, exc))
                    continue
                chunks.append("=== {} ({} chars) ===\n{}".format(name, len(body), body))
            return True, "Topic '{}' ({} file(s)):\n\n{}".format(
                topic, len(files), "\n\n".join(chunks)
            )

        if tool_name == "read_file":
            topic = args.get("topic")
            filename = args.get("filename")
            abs_p, err = self._file_path(topic, filename, auto_create_topic=False)
            if err:
                return False, err
            if not os.path.isfile(abs_p):
                return False, "Error: file '{}' does not exist in topic '{}'.".format(filename, topic)
            line_from = self._as_int(args.get("line_from"), 0) or 0
            line_to = self._as_int(args.get("line_to"), 0) or 0
            try:
                content = read_text_file(abs_p)
            except OSError as exc:
                return False, "Error reading '{}': {}".format(filename, exc)
            return True, "Topic: {} | File: {}\n{}".format(
                topic, filename, format_text_with_line_positions(content, line_from, line_to)
            )

        if tool_name == "create_file":
            topic = args.get("topic")
            filename = args.get("filename")
            content = args.get("content", "")
            if not isinstance(content, str):
                content = str(content)
            content = sanitize_text(content)
            abs_p, err = self._file_path(topic, filename, auto_create_topic=True)
            if err:
                return False, err
            if os.path.exists(abs_p):
                return False, (
                    "File '{}' already exists in topic '{}' (not overwritten). "
                    "Use append_file, insert_text, replace_range, or delete_range to edit it."
                ).format(filename, topic)
            try:
                write_text_file(abs_p, content)
            except OSError as exc:
                return False, "Error creating '{}': {}".format(filename, exc)
            return True, "Created file '{}/{}' in {} ({} chars).".format(
                topic, filename, self.area_label, len(content)
            )

        if tool_name == "append_file":
            topic = args.get("topic")
            filename = args.get("filename")
            text = args.get("text")
            if not isinstance(text, str):
                return False, "Error: required argument 'text' is missing."
            text = sanitize_text(text)
            abs_p, err = self._file_path(topic, filename, auto_create_topic=True)
            if err:
                return False, err
            try:
                append_text_file(abs_p, text)
            except OSError as exc:
                return False, "Error appending to '{}': {}".format(filename, exc)
            return True, "Appended {} chars to '{}/{}' in {}.".format(
                len(text), topic, filename, self.area_label
            )

        if tool_name == "insert_text":
            topic = args.get("topic")
            filename = args.get("filename")
            text = args.get("text")
            pos = self._as_int(args.get("pos"), None)
            if not isinstance(text, str) or pos is None or pos < 0:
                return False, "Error: required arguments 'pos' (>=0) and 'text'."
            text = sanitize_text(text)
            abs_p, err = self._file_path(topic, filename, auto_create_topic=False)
            if err:
                return False, err
            if not os.path.isfile(abs_p):
                return False, "Error: file '{}' does not exist in topic '{}'.".format(filename, topic)
            try:
                content = read_text_file(abs_p)
            except OSError as exc:
                return False, "Error reading '{}': {}".format(filename, exc)
            if pos > len(content):
                return False, "Error: pos {} out of range [0..{}].".format(pos, len(content))
            new_content = content[:pos] + text + content[pos:]
            try:
                write_text_file(abs_p, new_content)
            except OSError as exc:
                return False, "Error writing '{}': {}".format(filename, exc)
            return True, "Inserted {} chars at pos {} into '{}/{}'. New length: {} chars.".format(
                len(text), pos, topic, filename, len(new_content)
            )

        if tool_name == "delete_range":
            topic = args.get("topic")
            filename = args.get("filename")
            s_pos = self._as_int(args.get("start_pos"), None)
            e_pos = self._as_int(args.get("end_pos"), None)
            if s_pos is None or e_pos is None or s_pos < 0 or e_pos < s_pos:
                return False, "Error: required arguments 'start_pos' (>=0) and 'end_pos' (>=start_pos)."
            abs_p, err = self._file_path(topic, filename, auto_create_topic=False)
            if err:
                return False, err
            if not os.path.isfile(abs_p):
                return False, "Error: file '{}' does not exist in topic '{}'.".format(filename, topic)
            try:
                content = read_text_file(abs_p)
            except OSError as exc:
                return False, "Error reading '{}': {}".format(filename, exc)
            if e_pos > len(content):
                return False, "Error: end_pos {} exceeds file length {}.".format(e_pos, len(content))
            new_content = content[:s_pos] + content[e_pos:]
            try:
                write_text_file(abs_p, new_content)
            except OSError as exc:
                return False, "Error writing '{}': {}".format(filename, exc)
            return True, "Deleted [{}..{}) ({} chars) from '{}/{}'. New length: {} chars.".format(
                s_pos, e_pos, e_pos - s_pos, topic, filename, len(new_content)
            )

        if tool_name == "replace_range":
            topic = args.get("topic")
            filename = args.get("filename")
            text = args.get("text")
            s_pos = self._as_int(args.get("start_pos"), None)
            e_pos = self._as_int(args.get("end_pos"), None)
            if not isinstance(text, str) or s_pos is None or e_pos is None or s_pos < 0 or e_pos < s_pos:
                return False, "Error: required arguments 'start_pos', 'end_pos', 'text'."
            text = sanitize_text(text)
            abs_p, err = self._file_path(topic, filename, auto_create_topic=False)
            if err:
                return False, err
            if not os.path.isfile(abs_p):
                return False, "Error: file '{}' does not exist in topic '{}'.".format(filename, topic)
            try:
                content = read_text_file(abs_p)
            except OSError as exc:
                return False, "Error reading '{}': {}".format(filename, exc)
            if e_pos > len(content):
                return False, "Error: end_pos {} exceeds file length {}.".format(e_pos, len(content))
            new_content = content[:s_pos] + text + content[e_pos:]
            try:
                write_text_file(abs_p, new_content)
            except OSError as exc:
                return False, "Error writing '{}': {}".format(filename, exc)
            return True, "Replaced [{}..{}) with {} chars in '{}/{}'. New length: {} chars.".format(
                s_pos, e_pos, len(text), topic, filename, len(new_content)
            )

        if tool_name == "rename_file":
            topic = args.get("topic")
            old_name = args.get("old_name")
            new_name = args.get("new_name")
            abs_old, err1 = self._file_path(topic, old_name, auto_create_topic=False)
            if err1:
                return False, err1
            abs_new, err2 = self._file_path(topic, new_name, auto_create_topic=False)
            if err2:
                return False, err2
            if not os.path.isfile(abs_old):
                return False, "Error: file '{}' does not exist in topic '{}'.".format(old_name, topic)
            if os.path.exists(abs_new):
                return False, "Error: target file '{}' already exists.".format(new_name)
            try:
                os.rename(abs_old, abs_new)
            except OSError as exc:
                return False, "Error renaming '{}' -> '{}': {}".format(old_name, new_name, exc)
            return True, "Renamed '{}' -> '{}' in topic '{}'.".format(old_name, new_name, topic)

        if tool_name == "copy_file":
            src_topic = args.get("src_topic")
            src_filename = args.get("src_filename")
            dst_topic = args.get("dst_topic") or src_topic
            dst_filename = args.get("dst_filename")
            abs_src, err1 = self._file_path(src_topic, src_filename, auto_create_topic=False)
            if err1:
                return False, err1
            abs_dst, err2 = self._file_path(dst_topic, dst_filename, auto_create_topic=True)
            if err2:
                return False, err2
            if not os.path.isfile(abs_src):
                return False, "Error: source file '{}/{}' does not exist.".format(src_topic, src_filename)
            if os.path.exists(abs_dst):
                return False, "Error: destination file '{}/{}' already exists.".format(dst_topic, dst_filename)
            try:
                shutil.copy2(abs_src, abs_dst)
            except OSError as exc:
                return False, "Error copying file: {}".format(exc)
            return True, "Copied '{}/{}' -> '{}/{}' in {}.".format(
                src_topic, src_filename, dst_topic, dst_filename, self.area_label
            )

        if tool_name == "delete_file":
            topic = args.get("topic")
            filename = args.get("filename")
            abs_p, err = self._file_path(topic, filename, auto_create_topic=False)
            if err:
                return False, err
            if not os.path.isfile(abs_p):
                return False, "Error: file '{}' does not exist in topic '{}'.".format(filename, topic)
            try:
                os.remove(abs_p)
            except OSError as exc:
                return False, "Error deleting '{}': {}".format(filename, exc)
            return True, "Deleted file '{}' from topic '{}' (topic subfolder itself is preserved).".format(
                filename, topic
            )

        if tool_name == "find_text":
            topic = args.get("topic")
            filename = args.get("filename")
            query = args.get("query")
            if not isinstance(query, str) or not query:
                return False, "Error: required argument 'query' must be non-empty."
            abs_p, err = self._file_path(topic, filename, auto_create_topic=False)
            if err:
                return False, err
            if not os.path.isfile(abs_p):
                return False, "Error: file '{}' does not exist in topic '{}'.".format(filename, topic)
            try:
                content = read_text_file(abs_p)
            except OSError as exc:
                return False, "Error reading '{}': {}".format(filename, exc)
            out = ['Matches for "{}" in \'{}/{}\':'.format(query, topic, filename)]
            pos = 0
            count = 0
            while True:
                idx = content.find(query, pos)
                if idx == -1:
                    break
                count += 1
                line_num = content.count("\n", 0, idx) + 1
                out.append("  #{}: line {}, chars [{}..{})".format(
                    count, line_num, idx, idx + len(query)
                ))
                pos = idx + len(query)
            if count == 0:
                out.append("  (no matches)")
            return True, "\n".join(out)

        if tool_name == "inspect_text":
            topic = args.get("topic")
            filename = args.get("filename")
            mode = args.get("mode", "lines")
            if not isinstance(mode, str) or not mode.strip():
                mode = "lines"
            abs_p, err = self._file_path(topic, filename, auto_create_topic=False)
            if err:
                return False, err
            if not os.path.isfile(abs_p):
                return False, "Error: file '{}' does not exist in topic '{}'.".format(filename, topic)
            s_pos = self._as_int(args.get("start_pos"), 0) or 0
            e_pos = self._as_int(args.get("end_pos"), 0) or 0
            try:
                content = read_text_file(abs_p)
            except OSError as exc:
                return False, "Error reading '{}': {}".format(filename, exc)
            return True, inspect_text_positions(content, mode, s_pos, e_pos)

        if tool_name == "backup_topic":
            return self._do_backup(args.get("topic"), args.get("date"))

        if tool_name == "list_backups":
            topic = args.get("topic")
            if not _valid_topic_name(topic):
                return False, "Error: invalid topic name '{}'.".format(topic)
            base = os.path.join(self.target_abs, self.backups_dirname, topic.strip())
            if not os.path.isdir(base):
                return True, "No backups for topic '{}'.".format(topic)
            lines = ["Backups for topic '{}':".format(topic)]
            try:
                date_names = sorted(os.listdir(base))
            except OSError as exc:
                return False, "Cannot list backups: {}".format(exc)
            for date_name in date_names:
                dpath = os.path.join(base, date_name)
                if not os.path.isdir(dpath):
                    continue
                try:
                    nums = sorted([n for n in os.listdir(dpath)
                                   if os.path.isdir(os.path.join(dpath, n))])
                except OSError:
                    nums = []
                if nums:
                    lines.append("  {}: backup(s) {}".format(
                        date_name, ", ".join("#" + n for n in nums)
                    ))
            if len(lines) == 1:
                lines.append("  (no backups yet)")
            return True, "\n".join(lines)

        if tool_name == "log_entry" and self.supports_log_entry:
            topic = args.get("topic")
            text = args.get("text")
            filename = args.get("filename") or "history.md"
            if not isinstance(text, str) or not text.strip():
                return False, "Error: required argument 'text' is missing or empty."
            abs_p, err = self._file_path(topic, filename, auto_create_topic=True)
            if err:
                return False, err
            stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
            clean_text = sanitize_text(text).replace("\r", " ").replace("\n", " ").strip()
            try:
                append_text_file(abs_p, "- [{}] {}\n".format(stamp, clean_text))
            except OSError as exc:
                return False, "Error writing log entry: {}".format(exc)
            return True, "Logged entry to '{}/{}' in {}: [{}] {}".format(
                topic, filename, self.area_label, stamp, clean_text
            )

        return False, "Error: unknown {} tool '{}'.".format(self.root_label, tool_name)


class DataStorageMcpServer(TopicStorageMcpServer):
    """Topic-folder storage for structured user data & documents (`datastorage/`)."""

    area_label = "datastorage/"
    root_label = "datastorage"
    purpose_label = "long-term user data, notes, and reference documents"
    supports_log_entry = False

    def get_usage_guide(self):
        return (
            "- `{name}` (`datastorage/`): Long-term user knowledge base organized by topic "
            "subfolders (`datastorage/<topic>/*.txt|*.md`). Completely self-sufficient: "
            "can create/rename topic subfolders, auto-create topics on `create_file`/`append_file`, "
            "inspect/edit/copy/rename/delete files, read a whole topic (`read_topic`), and make "
            "dated numbered backups (`backup_topic`). Topic subfolders can NEVER be deleted. "
            "NEVER use `scripts` to touch `datastorage/`."
        ).format(name=self.name)


class SkillsMcpServer(TopicStorageMcpServer):
    """Topic-folder storage for agent skills, playbooks, and action logs (`skills/`)."""

    area_label = "skills/"
    root_label = "skills"
    purpose_label = "agent skills, how-to procedures, and past action logs"
    supports_log_entry = True

    def get_usage_guide(self):
        return (
            "- `{name}` (`skills/`): Agent's own procedural memory organized by topic subfolders "
            "(`skills/<topic>/*.txt|*.md`, e.g., `skill.md` for how-to instructions and `history.md` "
            "for logs of what you already did). Completely self-sufficient: can create/rename topic "
            "subfolders, auto-create topics on `create_file`/`append_file`/`log_entry`, "
            "inspect/edit/copy/rename/delete files, read a whole topic (`read_topic`), and back up "
            "topics (`backup_topic`). Topic subfolders can NEVER be deleted. "
            "Check `skills__list_tree` when starting familiar tasks, and log lessons via `skills__log_entry`."
        ).format(name=self.name)


# =============================================================================
#  Section 6: Extensible MCP Handler Registry & In-Process MCP Router
# =============================================================================
#
#  ============================================================================
#   HOW TO ADD A NEW MCP SERVER TO qdagenpy (DEVELOPER GUIDE)
#  ============================================================================
#
#  Overview:
#   qdagenpy routes all tool discovery and execution through the in-process
#   `McpRouter` class, configured via `mcp_servers.conf`. Adding a new MCP
#   server requires NO changes to `main()`, the HTTP/HTTPS client, or the LLM
#   prompt loop.
#
#  Step-by-Step Methodology to Add a New MCP Server (e.g. "notes"):
#
#   STEP 1 — Create a subclass of `BaseMcpServer`:
#     class NotesMcpServer(BaseMcpServer):
#         target_is_dir = False  # True = auto-create directory, False = file
#
#         def get_usage_guide(self):
#             return "- `{}`: Quick note-taking server.".format(self.name)
#
#         def get_tools_schema(self):
#             return [
#                 make_tool_schema(
#                     self.name, "add_note",
#                     "Save a quick note.",
#                     {
#                         "type": "object",
#                         "properties": {
#                             "text": {"type": "string", "description": "Note text."}
#                         },
#                         "required": ["text"],
#                     },
#                 )
#             ]
#
#         def call_tool(self, tool_name, arguments):
#             if tool_name == "add_note":
#                 text = (arguments or {}).get("text", "")
#                 append_text_file(self.target_abs, text + "\n")
#                 return True, "Saved note."
#             return False, "Unknown notes tool: {}".format(tool_name)
#
#   STEP 2 — Register the handler class in `MCP_HANDLERS` right below:
#     "notes": NotesMcpServer,
#
#   STEP 3 — Add a `[server]` block to `mcp_servers.conf` next to `qdagenpy.py`:
#     [server]
#     name = notes
#     handler = notes
#     enabled = 1
#     target = notes.txt
#     description = Quick note-taking MCP server
#
#   STEP 4 — Restart `qdagenpy.py`. `McpRouter` will automatically create
#   `notes.txt` (or directory if `target_is_dir = True`), expose its tools to
#   the LLM as `notes__add_note`, and require user y/n approval before running.
# =============================================================================

MCP_HANDLERS = {
    "memory": MemoryMcpServer,
    "workspace": WorkspaceMcpServer,
    "scripts": ScriptsMcpServer,
    "datastorage": DataStorageMcpServer,
    "skills": SkillsMcpServer,
}


def ensure_default_mcp_config(conf_path):
    """Create default `mcp_servers.conf` if it does not exist."""
    if os.path.isfile(conf_path):
        return
    default_conf = (
        "# MCP Servers Configuration File (loaded by qdagenpy McpRouter)\n"
        "# Paths in 'target' are resolved relative to qdagenpy.py's directory.\n\n"
        "[server]\n"
        "name = memory\n"
        "handler = memory\n"
        "enabled = 1\n"
        "target = memory.txt\n"
        "description = Short personal facts and user preferences (remember, forget, list_memories)\n\n"
        "[server]\n"
        "name = workspace\n"
        "handler = workspace\n"
        "enabled = 1\n"
        "target = workspace\n"
        "description = Primary working files & nested folders inside workspace/ (use directly, not via scripts)\n\n"
        "[server]\n"
        "name = scripts\n"
        "handler = scripts\n"
        "enabled = 1\n"
        "target = scripts\n"
        "description = Computational/automation scripts ONLY inside scripts/ (not for general file management)\n\n"
        "[server]\n"
        "name = datastorage\n"
        "handler = datastorage\n"
        "enabled = 1\n"
        "target = datastorage\n"
        "description = Topic-folder user data & documents with numbered backups inside datastorage/\n\n"
        "[server]\n"
        "name = skills\n"
        "handler = skills\n"
        "enabled = 1\n"
        "target = skills\n"
        "description = Topic-folder agent skills, playbooks, and action logs inside skills/\n"
    )
    write_text_file(conf_path, default_conf)


class McpRouter(object):
    """
    In-process MCP router that loads `mcp_servers.conf`, initializes active
    MCP server instances, aggregates their OpenAI tool schemas, and dispatches
    confirmed tool invocations cleanly without OS-specific IPC.
    """

    def __init__(self, base_dir, mcp_conf_path):
        self.base_dir = base_dir
        self.servers = {}
        self.server_order = []
        self._load_config(mcp_conf_path)

    def _load_config(self, conf_path):
        if not os.path.isfile(conf_path):
            return

        blocks = []
        current = None
        for raw_line in read_text_file(conf_path).splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith(";"):
                continue
            if line == "[server]":
                current = {"enabled": "1"}
                blocks.append(current)
            elif current is not None and "=" in line:
                k, v = line.split("=", 1)
                current[k.strip()] = v.strip()

        for blk in blocks:
            name = blk.get("name", "").strip()
            handler_name = blk.get("handler", "").strip()
            target_rel = blk.get("target", "").strip()
            desc = blk.get("description", "").strip()
            enabled = parse_bool_val(blk.get("enabled", "1"), True)

            if not enabled or not name:
                continue

            cls = MCP_HANDLERS.get(handler_name)
            if cls is None:
                safe_stderr(
                    "[router] Unknown MCP handler '{}' for server '{}'; skipping.\n".format(
                        handler_name, name
                    )
                )
                continue

            target_abs = os.path.join(self.base_dir, target_rel) if target_rel else self.base_dir
            if cls.target_is_dir:
                ensure_dir(target_abs)
            elif not os.path.isfile(target_abs):
                write_text_file(target_abs, "")

            srv = cls(name, handler_name, target_abs, self.base_dir, desc)
            self.servers[name] = srv
            self.server_order.append(name)

    def get_all_tools_schema(self):
        tools = []
        for name in self.server_order:
            tools.extend(self.servers[name].get_tools_schema())
        return tools

    def get_memory_file_path(self):
        for name in self.server_order:
            srv = self.servers[name]
            if srv.handler == "memory":
                return srv.target_abs
        return None

    def call(self, server_name, tool_name, arguments):
        srv = self.servers.get(server_name)
        if srv is None:
            return False, "Error: MCP server '{}' is not available or disabled.".format(server_name)
        try:
            ok, res = srv.call_tool(tool_name, arguments)
            return ok, sanitize_text(str(res))
        except Exception as exc:
            return False, "Error inside MCP server '{}': {}".format(server_name, exc)


# =============================================================================
#  Section 7: Personality (`soul.md`), Reasoning Extraction & Tool Parsing
# =============================================================================

def ensure_default_soul(soul_path):
    """Create default `soul.md` personality file if it does not exist."""
    if os.path.isfile(soul_path):
        return
    default_soul = (
        "# qdagenpy Personality (soul.md)\n\n"
        "You are qdagenpy, a helpful, precise, and honest local AI assistant.\n"
        "You communicate clearly in the user's language.\n"
        "Always choose the dedicated MCP server for each task directly instead of\n"
        "writing shell/Python scripts to manipulate files or folders.\n"
        "If the user denies an MCP call, respect their decision and offer alternatives.\n"
    )
    write_text_file(soul_path, default_soul)


def build_system_prompt(soul_path, router):
    """
    Combine `soul.md`, clear MCP server selection use-cases, tool rules,
    and current persistent `memory.txt`.
    """
    parts = []
    if os.path.isfile(soul_path):
        soul = read_text_file(soul_path).strip()
        if soul:
            parts.append(soul)

    guide_lines = [
        "## MCP Server Selection Guide (Use Cases & Rules)",
        "Always pick the right dedicated MCP server directly:",
    ]
    for name in router.server_order:
        srv = router.servers[name]
        guide_lines.append(srv.get_usage_guide())

    guide_lines.extend([
        "",
        "### Strict Operational Rules",
        "1. NEVER create or run a script in `scripts/` to create folders or to read, write, edit, "
        "rename, copy, or delete files in `workspace/`, `datastorage/`, or `skills/`. "
        "Those MCP servers already provide direct, safe tools for every file and folder operation.",
        "2. Before editing existing file fragments (`copy_with_*`, `insert_text`, `delete_range`, "
        "`replace_range`), inspect exact 0-based character positions using `read_file`, "
        "`inspect_text`, or `find_text`.",
        "3. In `datastorage/` and `skills/`, topic subfolders can be created and renamed freely "
        "(and are auto-created on `create_file`/`append_file`/`log_entry`), only `.txt`/`.md`/`.markdown` "
        "files are stored inside a topic (no nested subfolders), and topic subfolders can NEVER be deleted.",
        "4. Use `backup_topic` before large edits in `datastorage/` or `skills/` when safety matters.",
        "5. Tool names follow `<server>__<tool>` format. If your runtime does not support native "
        "OpenAI tool_calls, you may emit: "
        '<tool_call>{"name":"<server>__<tool>","arguments":{...}}</tool_call>',
    ])
    parts.append("\n".join(guide_lines))

    mem_path = router.get_memory_file_path()
    if mem_path and os.path.isfile(mem_path):
        mem_txt = read_text_file(mem_path).strip()
        if mem_txt:
            parts.append("## Current Persistent Memory\n" + mem_txt)

    return sanitize_text("\n\n".join(parts))


def extract_reasoning_and_visible(msg):
    """
    Extract model reasoning from dedicated JSON fields (`reasoning_content`,
    `reasoning`, `thinking`, `reasoning_details`) AND from inline tags in
    `content` (`<|channel>thought...<channel|>`, `think` tags,
    `<thought>...</thought>`, `<|thought|>...<|/thought|>`).
    Returns (thought_text, visible_text).
    """
    thoughts = []

    for field in ("reasoning_content", "reasoning", "thinking"):
        val = msg.get(field)
        if isinstance(val, str) and val.strip():
            thoughts.append(sanitize_text(val).strip())
            break

    if not thoughts:
        details = msg.get("reasoning_details")
        if isinstance(details, list):
            for item in details:
                if isinstance(item, dict):
                    txt = item.get("text") or item.get("summary")
                    if isinstance(txt, str) and txt.strip():
                        thoughts.append(sanitize_text(txt).strip())

    raw_content = msg.get("content")
    if not isinstance(raw_content, str):
        raw_content = ""
    raw_content = sanitize_text(raw_content)

    tag_pairs = [
        ("<|channel>thought", "<channel|>"),
        ("<thi" + "nk>", "</thi" + "nk>"),
        ("<thought>", "</thought>"),
        ("<|thought|>", "<|/thought|>"),
    ]

    visible_parts = []
    pos = 0
    while pos < len(raw_content):
        earliest_idx = -1
        matched_pair = None
        for open_tag, close_tag in tag_pairs:
            idx = raw_content.find(open_tag, pos)
            if idx != -1 and (earliest_idx == -1 or idx < earliest_idx):
                earliest_idx = idx
                matched_pair = (open_tag, close_tag)

        if earliest_idx == -1:
            visible_parts.append(raw_content[pos:])
            break

        if earliest_idx > pos:
            visible_parts.append(raw_content[pos:earliest_idx])

        open_tag, close_tag = matched_pair
        inner_start = earliest_idx + len(open_tag)
        close_idx = raw_content.find(close_tag, inner_start)
        if close_idx == -1:
            inner = raw_content[inner_start:].strip()
            if inner:
                thoughts.append(inner)
            break

        inner = raw_content[inner_start:close_idx].strip()
        if inner:
            thoughts.append(inner)
        pos = close_idx + len(close_tag)

    return "\n".join(thoughts), "".join(visible_parts)


def split_mcp_tool_name(combined):
    """Split `<server>__<tool>` into (server_name, tool_name) or (None, None)."""
    if not isinstance(combined, str) or "__" not in combined:
        return None, None
    srv, tool = combined.split("__", 1)
    if not srv or not tool:
        return None, None
    return srv, tool


def parse_tool_calls(msg, visible_text):
    """
    Parse either native OpenAI `tool_calls` array or fallback `<tool_call>` tags.
    Returns (parsed_calls, raw_tool_calls_for_history, cleaned_visible_text).
    """
    raw_tc = msg.get("tool_calls")
    parsed = []

    if isinstance(raw_tc, list) and raw_tc:
        clean_raw_tc = sanitize_obj(raw_tc)
        for idx, tc in enumerate(clean_raw_tc):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            fn_name = fn.get("name", "")
            srv, tool = split_mcp_tool_name(fn_name)
            if not srv:
                continue
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    args_obj = json.loads(raw_args) if raw_args.strip() else {}
                except ValueError:
                    args_obj = {}
            elif isinstance(raw_args, dict):
                args_obj = raw_args
            else:
                args_obj = {}
            if not isinstance(args_obj, dict):
                args_obj = {}
            parsed.append({
                "id": str(tc.get("id") or "call_{}".format(idx)),
                "server": srv,
                "tool": tool,
                "arguments": sanitize_obj(args_obj),
            })
        return parsed, clean_raw_tc, visible_text

    if "<tool_call>" in visible_text:
        synth_raw = []
        cleaned_chunks = []
        pos = 0
        open_tag = "<tool_call>"
        close_tag = "</tool_call>"

        while pos < len(visible_text):
            s = visible_text.find(open_tag, pos)
            if s == -1:
                cleaned_chunks.append(visible_text[pos:])
                break
            cleaned_chunks.append(visible_text[pos:s])
            e = visible_text.find(close_tag, s + len(open_tag))
            if e == -1:
                cleaned_chunks.append(visible_text[s:])
                break
            inner = visible_text[s + len(open_tag):e].strip()
            try:
                obj = json.loads(inner)
            except ValueError:
                obj = None
            if isinstance(obj, dict):
                fn_name = obj.get("name", "")
                srv, tool = split_mcp_tool_name(fn_name)
                if srv:
                    raw_args = obj.get("arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            args_obj = json.loads(raw_args) if raw_args.strip() else {}
                        except ValueError:
                            args_obj = {}
                    elif isinstance(raw_args, dict):
                        args_obj = raw_args
                    else:
                        args_obj = {}
                    args_obj = sanitize_obj(args_obj)
                    call_id = "call_fallback_{}".format(len(parsed) + 1)
                    parsed.append({
                        "id": call_id,
                        "server": srv,
                        "tool": tool,
                        "arguments": args_obj,
                    })
                    synth_raw.append({
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": json.dumps(args_obj, ensure_ascii=False),
                        },
                    })
            pos = e + len(close_tag)

        return parsed, synth_raw, "".join(cleaned_chunks)

    return [], None, visible_text


def confirm_mcp_call(tc):
    """
    Display full MCP action details under `"mcp"` and ask for explicit (y/n)
    approval. Re-prompts on unrecognized input (e.g., wrong keyboard layout).
    """
    pretty_args = json.dumps(sanitize_obj(tc["arguments"]), ensure_ascii=False, indent=2)
    safe_print('"mcp"')
    safe_print("MCP server: {}".format(tc["server"]))
    safe_print("Tool:       {}".format(tc["tool"]))
    safe_print("Arguments:\n{}".format(pretty_args))

    approved = False
    while True:
        ans = safe_input("Allow this MCP action? (y/n): ")
        if ans is None:
            approved = False
            break
        trimmed = ans.strip().lower()
        if trimmed in ("y", "yes"):
            approved = True
            break
        if trimmed in ("n", "no"):
            approved = False
            break
        safe_print("Unrecognized answer (check keyboard layout). Please enter Latin 'y' or 'n'.")

    # Blank line transition after confirmation prompt
    safe_print("")
    return approved


# =============================================================================
#  Section 8: Main Interactive Agent REPL (`qdagenpy`)
# =============================================================================

def build_llm_payload(cfg, history, router):
    """Assemble OpenAI-compatible `/v1/chat/completions` JSON request body."""
    payload = {
        "model": cfg.model,
        "stream": False,
        "messages": history,
        "tools": router.get_all_tools_schema(),
        "tool_choice": "auto",
    }
    if cfg.reasoning_effort and cfg.reasoning_effort.lower() != "off":
        payload["reasoning_effort"] = cfg.reasoning_effort
    if cfg.enable_thinking == 1:
        payload["chat_template_kwargs"] = {"enable_thinking": True}
    elif cfg.enable_thinking == 0:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def main():
    setup_console_io()

    base_dir = get_base_dir()
    qd_conf_path = os.path.join(base_dir, "qdagenpy.conf")
    soul_path = os.path.join(base_dir, "soul.md")
    mcp_conf_path = os.path.join(base_dir, "mcp_servers.conf")

    ensure_default_qd_config(qd_conf_path)
    ensure_default_soul(soul_path)
    ensure_default_mcp_config(mcp_conf_path)

    cfg = load_qd_config(qd_conf_path)
    router = McpRouter(base_dir, mcp_conf_path)

    history = [
        {"role": "system", "content": build_system_prompt(soul_path, router)}
    ]

    scheme = "https" if cfg.use_https else "http"
    safe_print("qdagenpy ready (LLM: {}://{}:{}{}, model: {})".format(
        scheme, cfg.host, cfg.port, cfg.path, cfg.model
    ))
    safe_print("Config file:    {}".format(qd_conf_path))
    safe_print("Base directory: {}".format(base_dir))
    safe_print("Auth / TLS:     api_key={}, tls_verify={}, timeout_sec={}".format(
        "configured" if cfg.api_key else "none",
        1 if cfg.tls_verify else 0,
        cfg.timeout_sec,
    ))
    safe_print("Reasoning:      enable_thinking={}, reasoning_effort={}".format(
        cfg.enable_thinking,
        cfg.reasoning_effort if cfg.reasoning_effort else "off",
    ))
    safe_print("Active MCP servers via router: {} ({})".format(
        len(router.server_order), ", ".join(router.server_order)
    ))

    missing_builtin = [h for h in ("datastorage", "skills") if h not in router.servers]
    if missing_builtin:
        safe_print(
            "[hint] Built-in MCP server(s) not enabled in mcp_servers.conf: {}. "
            "Delete mcp_servers.conf to regenerate defaults or add their [server] blocks.".format(
                ", ".join(missing_builtin)
            )
        )

    safe_print("Type /exit or press Ctrl+D / Ctrl+Z to quit.\n")

    while True:
        safe_print('"you"')
        user_line = safe_input("")
        if user_line is None:
            safe_print("")
            break

        user_text = sanitize_text(user_line).strip()
        if not user_text:
            continue
        if user_text in ("/exit", "/quit"):
            break

        history.append({"role": "user", "content": user_text})

        for round_idx in range(MAX_AGENT_TOOL_ROUNDS):
            history[0]["content"] = build_system_prompt(soul_path, router)

            payload = build_llm_payload(cfg, history, router)
            ok, status, resp_text, err = http_post_json(cfg, payload)

            if not ok:
                safe_print('"bot"\n[LLM connection error] {}'.format(err))
                break

            if status < 200 or status >= 300:
                safe_print('"bot"\n[LLM HTTP {}] {}'.format(status, resp_text or "(empty body)"))
                break

            if cfg.debug_raw:
                safe_stderr("[debug_raw] {}\n".format(resp_text))

            try:
                resp_json = json.loads(resp_text)
            except ValueError as exc:
                safe_print('"bot"\n[Error] Failed to parse JSON from LLM server: {}'.format(exc))
                break

            choices = resp_json.get("choices")
            if not isinstance(choices, list) or not choices:
                safe_print('"bot"\n[Error] LLM response has no choices.')
                break

            msg = choices[0].get("message")
            if not isinstance(msg, dict):
                safe_print('"bot"\n[Error] LLM response choice has no message.')
                break

            thought_text, visible_text = extract_reasoning_and_visible(msg)
            if thought_text:
                safe_print('"thk"\n{}'.format(thought_text))

            calls, raw_tc, clean_text = parse_tool_calls(msg, visible_text)

            if not calls:
                reply = clean_text.strip()
                history.append({"role": "assistant", "content": reply})
                safe_print('"bot"\n{}'.format(reply))
                break

            interim = clean_text.strip()
            assistant_entry = {
                "role": "assistant",
                "content": interim if interim else None,
                "tool_calls": raw_tc,
            }
            history.append(assistant_entry)

            if interim:
                safe_print('"bot"\n{}'.format(interim))

            for tc in calls:
                if not confirm_mcp_call(tc):
                    tool_output = "Permission denied by user. Do not retry without asking."
                    safe_print("Denied by user.\n")
                else:
                    mcp_ok, tool_output = router.call(tc["server"], tc["tool"], tc["arguments"])
                    safe_print("MCP status: {}".format("OK" if mcp_ok else "ERROR"))
                    if not mcp_ok and tool_output:
                        safe_print("MCP detail: {}".format(tool_output))
                    safe_print("")

                history.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": sanitize_text(tool_output),
                })

            if round_idx + 1 == MAX_AGENT_TOOL_ROUNDS:
                safe_print('"bot"\n[Reached maximum MCP tool iterations ({}) for this turn.]'.format(
                    MAX_AGENT_TOOL_ROUNDS
                ))


if __name__ == "__main__":
    main()
