"""Cross-platform credential & optional MCP binding manager for Course_Distill.

Priority order for credentials (zero plaintext passwords needed on disk):
1. Encrypted local store: ``%LOCALAPPDATA%/Course_Distill/accounts.private`` (Windows DPAPI)
   or ``~/.config/course_distill/accounts.private`` (0600 on macOS/Linux)
2. ``config/accounts.local.json`` (gitignored local override)

Default single-account workflow uses ``account1`` via ``course-distill login``.
Additional named accounts (``--account <name>``) are purely optional.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
LOCAL_ACCOUNTS_FILE = ROOT / "config" / "accounts.local.json"


def standalone_store_dir() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home()))
        return base / "Course_Distill"
    return Path.home() / ".config" / "course_distill"


def standalone_store_path() -> Path:
    return standalone_store_dir() / "accounts.private"


@dataclass
class AccountConfig:
    name: str
    student_id: str
    password: str
    otp_secret: str = ""
    access_mode: str = "auto"  # auto | direct | webvpn
    mcp_enabled: bool = False
    mcp_server: str = "fudan-campus"
    vps_endpoint: str = ""
    default_output_dir: str = ""
    source: str = "config"

    def apply_env(self) -> None:
        """Populate environment and icourse config globals BEFORE importing icourse clients."""
        os.environ["StuId"] = self.student_id
        os.environ["UISPsw"] = self.password
        os.environ["UIS_OTP_SECRET"] = self.otp_secret
        try:
            from course_distill.icourse import config as ic_cfg
            ic_cfg.STUDENT_ID = self.student_id
            ic_cfg.PASSWORD = self.password
            ic_cfg.UIS_OTP_SECRET = self.otp_secret
        except Exception:
            pass


def _dpapi_decrypt(blob: bytes) -> bytes:
    if os.name != "nt":
        return blob
    import win32crypt
    return win32crypt.CryptUnprotectData(blob, None, None, None, 1)[1]


def _dpapi_encrypt(raw: bytes, desc: str = "Course_Distill") -> bytes:
    if os.name != "nt":
        return raw
    import win32crypt
    return win32crypt.CryptProtectData(raw, desc, None, None, None, 1)


def _read_legacy_dpapi(workspace: Path) -> dict[str, Any] | None:
    priv = workspace / "settings.private"
    if not priv.is_file():
        return None
    try:
        data = json.loads(_dpapi_decrypt(priv.read_bytes()).decode("utf-8"))
        return data.get("values") or {}
    except Exception:
        return None


def _read_standalone_store() -> dict[str, dict[str, Any]]:
    path = standalone_store_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(_dpapi_decrypt(path.read_bytes()).decode("utf-8"))
        return data.get("accounts") or {}
    except Exception:
        return {}


def save_standalone_store(accounts_map: dict[str, dict[str, Any]]) -> Path:
    d = standalone_store_dir()
    d.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        try:
            os.chmod(d, 0o700)
        except OSError:
            pass
    path = standalone_store_path()
    payload = json.dumps({"version": 1, "accounts": accounts_map}, ensure_ascii=False).encode("utf-8")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(_dpapi_encrypt(payload, "Course_Distill_Accounts"))
    if os.name != "nt":
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
    tmp.replace(path)
    return path


def _default_accounts_spec() -> dict[str, dict[str, Any]]:
    """Default single-account skeleton; any extra named accounts stored locally are loaded automatically."""
    return {
        "account1": {
            "access_mode": "auto",
            "mcp_enabled": False,
            "mcp_server": "",
            "vps_endpoint": "",
            "default_output_dir": "",
        },
    }


def load_account(name: str = "account1") -> AccountConfig:
    specs = _default_accounts_spec()
    standalone = _read_standalone_store()
    for k, v in standalone.items():
        specs.setdefault(k, {}).update(v)
    if LOCAL_ACCOUNTS_FILE.is_file():
        custom = json.loads(LOCAL_ACCOUNTS_FILE.read_text(encoding="utf-8-sig"))
        for k, v in (custom.get("accounts") or {}).items():
            specs.setdefault(k, {}).update(v)

    if name not in specs:
        raise KeyError(f"Unknown account '{name}'. Available: {sorted(specs.keys())}")

    entry = specs[name]
    stu_id = str(entry.get("student_id") or "").strip()
    password = str(entry.get("password") or "").strip()
    otp = str(entry.get("otp_secret") or "").strip()
    source = (
        f"dpapi:{standalone_store_path()}"
        if name in standalone and standalone[name].get("student_id")
        else "accounts.local.json"
    )

    if (not stu_id or not password) and entry.get("dpapi_workspace"):
        vals = _read_legacy_dpapi(Path(entry["dpapi_workspace"]))
        if vals:
            stu_id = stu_id or str(vals.get("STUID") or vals.get("StuId") or "").strip()
            password = password or str(vals.get("UISPSW") or vals.get("UISPsw") or "").strip()
            otp = otp or str(vals.get("UIS_OTP_SECRET") or "").strip()
            source = f"legacy_dpapi:{entry['dpapi_workspace']}"

    if not stu_id or not password:
        raise RuntimeError(
            f"Account '{name}' missing credentials. Run `course-distill login --account {name}` "
            f"or configure config/accounts.local.json."
        )

    return AccountConfig(
        name=name,
        student_id=stu_id,
        password=password,
        otp_secret=otp,
        access_mode=str(entry.get("access_mode") or "auto"),
        mcp_enabled=bool(entry.get("mcp_enabled", False)),
        mcp_server=str(entry.get("mcp_server") or ""),
        vps_endpoint=str(entry.get("vps_endpoint") or ""),
        default_output_dir=str(entry.get("default_output_dir") or ""),
        source=source,
    )


def migrate_from_legacy() -> dict[str, Any]:
    """Copy credentials from legacy iCourseNotes DPAPI stores into standalone Course_Distill DPAPI store."""
    existing = _read_standalone_store()
    migrated = []
    for name, defaults in _default_accounts_spec().items():
        try:
            acc = load_account(name)
            existing[name] = {
                "student_id": acc.student_id,
                "password": acc.password,
                "otp_secret": acc.otp_secret,
                "access_mode": acc.access_mode,
                "mcp_enabled": acc.mcp_enabled,
                "mcp_server": acc.mcp_server,
                "vps_endpoint": acc.vps_endpoint,
                "default_output_dir": acc.default_output_dir,
            }
            migrated.append(name)
        except Exception:
            continue
    store_path = save_standalone_store(existing)
    return {"store_path": str(store_path), "migrated_accounts": migrated}


def list_accounts() -> list[dict[str, Any]]:
    specs = _default_accounts_spec()
    for k, v in _read_standalone_store().items():
        specs.setdefault(k, {}).update(v)
    if LOCAL_ACCOUNTS_FILE.is_file():
        custom = json.loads(LOCAL_ACCOUNTS_FILE.read_text(encoding="utf-8-sig"))
        for k, v in (custom.get("accounts") or {}).items():
            specs.setdefault(k, {}).update(v)
    out = []
    for name, entry in specs.items():
        ready = False
        try:
            acc = load_account(name)
            ready = True
            src = acc.source
        except Exception:
            src = "unconfigured"
        out.append({
            "name": name,
            "ready": ready,
            "mcp_enabled": bool(entry.get("mcp_enabled", False)),
            "mcp_server": entry.get("mcp_server") or "",
            "default_output_dir": entry.get("default_output_dir") or "",
            "source": src,
        })
    return out
