"""Evidence-grounded suspicious static indicator extraction for ELF, PE, and Mach-O binaries."""

from __future__ import annotations

import re
from typing import Any

SUSPICIOUS_API_CATEGORIES: dict[str, set[str]] = {
    "process_injection_and_memory": {
        "virtualalloc",
        "virtualallocex",
        "virtualprotect",
        "virtualprotectex",
        "writeprocessmemory",
        "readprocessmemory",
        "createremotethread",
        "ntcreatethreadex",
        "queueuserapc",
        "setthreadcontext",
        "rtlmovememory",
        "mmap",
        "mprotect",
    },
    "command_and_process_execution": {
        "system",
        "popen",
        "execve",
        "execl",
        "execlp",
        "execvp",
        "shellexecute",
        "shellexecutea",
        "shellexecutew",
        "winexec",
        "createprocess",
        "createprocessa",
        "createprocessw",
        "posix_spawn",
        "nstask",
    },
    "anti_debug_and_evasion": {
        "isdebuggerpresent",
        "checkremotedebuggerpresent",
        "ntqueryinformationprocess",
        "outputdebugstring",
        "ptrace",
        "sysctl",
        "gettickcount",
        "queryperformancecounter",
    },
    "network_and_c2": {
        "socket",
        "connect",
        "bind",
        "listen",
        "accept",
        "send",
        "recv",
        "wsastartup",
        "internetopen",
        "internetopena",
        "internetopenw",
        "internetopenurl",
        "httpsendrequest",
        "urldownloadtofile",
        "curl_easy_perform",
        "getaddrinfo",
    },
    "cryptography_and_encoding": {
        "cryptacquirecontext",
        "cryptencrypt",
        "cryptdecrypt",
        "cryptgenrandom",
        "bcryptencrypt",
        "bcryptdecrypt",
        "evp_encryptinit",
        "evp_decryptinit",
        "cccrypt",
    },
    "persistence_and_registry": {
        "regopenkey",
        "regopenkeyex",
        "regsetvalue",
        "regsetvalueex",
        "createservice",
        "startservice",
        "openprocess",
        "adjusttokenprivileges",
    },
    "dynamic_loading": {
        "loadlibrary",
        "loadlibrarya",
        "loadlibraryw",
        "getprocaddress",
        "dlopen",
        "dlsym",
    },
}

URL_PATTERN = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
IPV4_PATTERN = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
SUSPICIOUS_STRING_TOKENS = (
    "/bin/sh",
    "/bin/bash",
    "cmd.exe",
    "powershell",
    "curl ",
    "wget ",
    "chmod +x",
    "currentversion\\run",
    "launchagents",
    "launchdaemons",
    "/etc/passwd",
    "/etc/shadow",
    "base64",
)


def categorize_strings(strings: list[str]) -> dict[str, list[str]]:
    """Categorize extracted printable strings into URLs, IPv4 addresses, paths, and commands."""
    urls: list[str] = []
    ipv4s: list[str] = []
    unix_paths: list[str] = []
    windows_paths: list[str] = []
    suspicious_tokens: list[str] = []

    for s in strings:
        for url_match in URL_PATTERN.findall(s):
            if url_match not in urls:
                urls.append(url_match)
        for ip_match in IPV4_PATTERN.findall(s):
            # Ignore version-like 0.0.0.0 unless explicitly matched; keep valid dotted quads
            if ip_match not in ipv4s:
                ipv4s.append(ip_match)
        if s.startswith("/") and len(s) > 2 and " " not in s:
            unix_paths.append(s)
        elif re.match(r"^[A-Za-z]:\\", s):
            windows_paths.append(s)

        lower = s.lower()
        if any(tok in lower for tok in SUSPICIOUS_STRING_TOKENS):
            suspicious_tokens.append(s)

    return {
        "urls": list(dict.fromkeys(urls))[:100],
        "ipv4_addresses": ipv4s[:100],
        "unix_paths": list(dict.fromkeys(unix_paths))[:100],
        "windows_paths": list(dict.fromkeys(windows_paths))[:100],
        "suspicious_commands_or_paths": list(dict.fromkeys(suspicious_tokens))[:100],
    }


def _normalize_symbol_name(name: str) -> str:
    return name.lstrip("_").split("@")[0].lower()


def extract_suspicious_indicators(
    *,
    metadata: dict[str, Any],
    sections: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    imported_functions: list[str],
    strings: list[str],
) -> dict[str, Any]:
    """Extract transparent, evidence-grounded static indicators from parsed binary artifacts.

    These are deterministic heuristic indicators for analyst triage, distinct from
    ML malware classification predictions.
    """
    indicators: list[dict[str, Any]] = []
    categorized = categorize_strings(strings)

    # 1. File-level entropy check
    file_entropy = float(metadata.get("file_entropy") or 0.0)
    if file_entropy >= 7.2:
        indicators.append(
            {
                "category": "high_entropy_binary",
                "severity": "high",
                "evidence": f"Overall file Shannon entropy is {file_entropy} bits/byte (>= 7.2), suggesting packing or encryption.",
                "details": {"file_entropy": file_entropy},
            }
        )

    # 2. High-entropy sections
    high_entropy_sections = [
        {"name": s.get("name"), "entropy": s.get("entropy"), "size": s.get("size")}
        for s in sections
        if float(s.get("entropy") or 0.0) >= 7.0 and int(s.get("size") or 0) > 0
    ]
    if high_entropy_sections:
        indicators.append(
            {
                "category": "high_entropy_sections",
                "severity": "medium",
                "evidence": f"Found {len(high_entropy_sections)} section(s) with Shannon entropy >= 7.0.",
                "details": {"sections": high_entropy_sections},
            }
        )

    # 3. Writable + Executable sections or segments
    wx_regions: list[str] = []
    for sec in sections:
        flags_text = " ".join(str(f) for f in sec.get("flags", [])).upper()
        if "WRITE" in flags_text and ("EXEC" in flags_text or "MEM_EXECUTE" in flags_text):
            wx_regions.append(f"section:{sec.get('name', 'unnamed')}")
    for seg in segments:
        flags_text = " ".join(str(f) for f in seg.get("flags", [])).upper()
        if ("W" in flags_text or "WRITE" in flags_text) and ("X" in flags_text or "EXEC" in flags_text):
            wx_regions.append(f"segment:{seg.get('name', 'unnamed')}")

    if wx_regions:
        indicators.append(
            {
                "category": "writable_executable_memory",
                "severity": "high",
                "evidence": f"Writable and executable memory regions detected: {', '.join(wx_regions)}.",
                "details": {"regions": wx_regions},
            }
        )

    # 4. Suspicious imported APIs
    matched_apis: dict[str, list[str]] = {}
    for raw_name in imported_functions:
        norm = _normalize_symbol_name(raw_name)
        for cat, vocab in SUSPICIOUS_API_CATEGORIES.items():
            if norm in vocab:
                matched_apis.setdefault(cat, [])
                if raw_name not in matched_apis[cat]:
                    matched_apis[cat].append(raw_name)

    for cat, funcs in matched_apis.items():
        severity = "high" if cat in {"process_injection_and_memory", "anti_debug_and_evasion"} else "medium"
        indicators.append(
            {
                "category": f"suspicious_api_{cat}",
                "severity": severity,
                "evidence": f"Imported {len(funcs)} API(s) in '{cat}': {', '.join(funcs[:10])}.",
                "details": {"apis": funcs},
            }
        )

    # 5. Suspicious strings / network artifacts
    if categorized["urls"]:
        indicators.append(
            {
                "category": "embedded_urls",
                "severity": "medium",
                "evidence": f"Found {len(categorized['urls'])} embedded URL(s) in binary strings.",
                "details": {"urls": categorized["urls"][:20]},
            }
        )
    if categorized["ipv4_addresses"]:
        indicators.append(
            {
                "category": "embedded_ipv4",
                "severity": "low",
                "evidence": f"Found {len(categorized['ipv4_addresses'])} IPv4 pattern(s) in strings.",
                "details": {"ipv4_addresses": categorized["ipv4_addresses"][:20]},
            }
        )
    if categorized["suspicious_commands_or_paths"]:
        indicators.append(
            {
                "category": "suspicious_string_tokens",
                "severity": "medium",
                "evidence": "Found shell/persistence command strings in binary.",
                "details": {"matches": categorized["suspicious_commands_or_paths"][:20]},
            }
        )

    # 6. Binary hardening checks
    if metadata.get("lief_parsed"):
        missing_mitigations = []
        if metadata.get("has_nx") is False:
            missing_mitigations.append("NX/DEP disabled")
        if metadata.get("is_pie") is False:
            missing_mitigations.append("PIE/ASLR disabled")
        if missing_mitigations:
            indicators.append(
                {
                    "category": "missing_binary_mitigations",
                    "severity": "info",
                    "evidence": f"Missing compile-time hardening: {', '.join(missing_mitigations)}.",
                    "details": {"missing": missing_mitigations},
                }
            )

    severity_counts = {"high": 0, "medium": 0, "low": 0, "info": 0}
    for item in indicators:
        sev = item.get("severity", "info")
        severity_counts[sev] = severity_counts.get(sev, 0) + 1

    return {
        "indicator_count": len(indicators),
        "severity_counts": severity_counts,
        "indicators": indicators,
        "matched_api_categories": matched_apis,
        "categorized_strings": categorized,
    }
