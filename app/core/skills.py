from __future__ import annotations

"""
Skills subsystem: manages dynamic capability injection via SKILL.md files.

Mirrors cinder-rs/core-skills/src/loader.rs and manager.rs.

Features:
- YAML frontmatter parsing in SKILL.md.
- Metadata discovery (agents/openai.yaml).
- Hierarchical root scanning (Repo, User, System, Admin).
- Dependency tracking (tool requirements).
- Throttled file watching (via SkillsWatcher).
"""

import os
import re
import yaml
import logging
import asyncio
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Optional, Dict, List, Set, Protocol
from enum import Enum

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Models (mirrors cinder-rs/core-skills/src/model.rs)
# ---------------------------------------------------------------------------

class SkillScope(str, Enum):
    USER = "user"
    REPO = "repo"
    SYSTEM = "system"
    ADMIN = "admin"

@dataclass
class SkillToolDependency:
    kind: str
    value: str
    description: Optional[str] = None
    transport: Optional[str] = None
    command: Optional[str] = None
    url: Optional[str] = None

@dataclass
class SkillDependencies:
    tools: List[SkillToolDependency] = field(default_factory=list)

@dataclass
class SkillPolicy:
    allow_implicit_invocation: Optional[bool] = None
    products: List[str] = field(default_factory=list)

@dataclass
class SkillInterface:
    display_name: Optional[str] = None
    short_description: Optional[str] = None
    icon_small: Optional[str] = None
    icon_large: Optional[str] = None
    brand_color: Optional[str] = None
    default_prompt: Optional[str] = None

@dataclass
class SkillMetadata:
    name: str
    description: str
    path_to_skills_md: Path
    scope: SkillScope
    contents: str = ""
    short_description: Optional[str] = None
    interface: Optional[SkillInterface] = None
    dependencies: Optional[SkillDependencies] = None
    policy: Optional[SkillPolicy] = None

@dataclass
class SkillLoadOutcome:
    skills: List[SkillMetadata] = field(default_factory=list)
    errors: List[Dict[str, str]] = field(default_factory=list)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SKILLS_FILENAME = "SKILL.md"
SKILLS_METADATA_DIR = "agents"
SKILLS_METADATA_FILENAME = "openai.yaml"
MAX_SCAN_DEPTH = 6

# ---------------------------------------------------------------------------
# Parser Helpers
# ---------------------------------------------------------------------------

def extract_frontmatter(contents: str) -> Optional[str]:
    """Extract YAML frontmatter between triple-dashes."""
    if not contents.startswith("---"):
        return None
    try:
        _, frontmatter, _ = contents.split("---", 2)
        return frontmatter
    except ValueError:
        return None

def strip_frontmatter(contents: str) -> str:
    """Remove frontmatter from the content."""
    if not contents.startswith("---"):
        return contents
    try:
        parts = contents.split("---", 2)
        if len(parts) >= 3:
            return parts[2].strip()
        return contents
    except ValueError:
        return contents

# ---------------------------------------------------------------------------
# SkillsManager
# ---------------------------------------------------------------------------

class SkillsManager:
    """
    Manages the lifecycle of skills across multiple search roots.
    
    Mirrors cinder-rs/core-skills/src/manager.rs.
    """
    
    def __init__(self) -> None:
        self._skills: Dict[str, SkillMetadata] = {}  # name -> metadata
        self._skills_by_path: Dict[Path, SkillMetadata] = {}
        self._outcome: SkillLoadOutcome = SkillLoadOutcome()

    @property
    def outcome(self) -> SkillLoadOutcome:
        return self._outcome

    async def reload(self, cwd: Optional[str] = None) -> None:
        """Rescan all roots and reload skills."""
        roots = self._get_effective_roots(cwd)
        new_outcome = SkillLoadOutcome()
        
        for root, scope in roots:
            if not root.is_dir():
                continue
            await self._discover_skills_under_root(root, scope, new_outcome)

        # Deduplicate and sort by scope priority
        # Repo > User > System > Admin
        scope_priority = {
            SkillScope.REPO: 0,
            SkillScope.USER: 1,
            SkillScope.SYSTEM: 2,
            SkillScope.ADMIN: 3
        }
        
        unique_skills = {}
        for skill in new_outcome.skills:
            if skill.name not in unique_skills:
                unique_skills[skill.name] = skill
            else:
                existing = unique_skills[skill.name]
                if scope_priority[skill.scope] < scope_priority[existing.scope]:
                    unique_skills[skill.name] = skill

        self._skills = unique_skills
        self._skills_by_path = {s.path_to_skills_md: s for s in self._skills.values()}
        self._outcome = new_outcome
        self._outcome.skills = sorted(self._skills.values(), key=lambda s: (scope_priority[s.scope], s.name))

    def _get_effective_roots(self, cwd: Optional[str]) -> List[tuple[Path, SkillScope]]:
        """Returns the list of paths to scan for skills."""
        roots = []
        if cwd:
            # Repo roots
            roots.append((Path(cwd) / ".agents" / "skills", SkillScope.REPO))
            roots.append((Path(cwd) / "skills", SkillScope.REPO))
        
        # User roots
        home = Path.home()
        roots.append((home / ".agents" / "skills", SkillScope.USER))
        
        # We could add System/Admin roots if needed (e.g. /etc/cinder/skills)
        
        return roots

    async def _discover_skills_under_root(self, root: Path, scope: SkillScope, outcome: SkillLoadOutcome) -> None:
        """Recursively scan for SKILL.md files."""
        # Using loop instead of rglob to respect MAX_SCAN_DEPTH
        queue = [(root, 0)]
        visited = set()
        
        while queue:
            current_dir, depth = queue.pop(0)
            if depth > MAX_SCAN_DEPTH or current_dir in visited:
                continue
            visited.add(current_dir)
            
            try:
                for entry in current_dir.iterdir():
                    if entry.name.startswith("."):
                        continue
                        
                    if entry.is_dir():
                        queue.append((entry, depth + 1))
                    elif entry.is_file() and entry.name == SKILLS_FILENAME:
                        skill = await self._parse_skill_file(entry, scope)
                        if skill:
                            outcome.skills.append(skill)
            except Exception as e:
                logger.warning(f"Failed to scan skills directory {current_dir}: {e}")

    async def _parse_skill_file(self, path: Path, scope: SkillScope) -> Optional[SkillMetadata]:
        """Parse SKILL.md and its associated metadata."""
        try:
            contents = path.read_text(encoding="utf-8")
            fm_text = extract_frontmatter(contents)
            
            name = path.parent.name
            description = ""
            short_description = None
            
            if fm_text:
                try:
                    fm = yaml.safe_load(fm_text)
                    if isinstance(fm, dict):
                        name = fm.get("name", name)
                        description = fm.get("description", "")
                        if "metadata" in fm and isinstance(fm["metadata"], dict):
                            short_description = fm["metadata"].get("short-description")
                except Exception as e:
                    logger.warning(f"Failed to parse frontmatter for {path}: {e}")

            # Try to load openai.yaml metadata
            loaded_meta = await self._load_skill_metadata(path.parent)
            
            return SkillMetadata(
                name=name,
                description=description,
                path_to_skills_md=path,
                scope=scope,
                contents=strip_frontmatter(contents),
                short_description=short_description,
                interface=loaded_meta.get("interface"),
                dependencies=loaded_meta.get("dependencies"),
                policy=loaded_meta.get("policy")
            )
        except Exception as e:
            logger.error(f"Failed to parse skill file {path}: {e}")
            return None

    async def _load_skill_metadata(self, skill_dir: Path) -> Dict[str, Any]:
        """Load agents/openai.yaml metadata."""
        meta_path = skill_dir / SKILLS_METADATA_DIR / SKILLS_METADATA_FILENAME
        if not meta_path.is_file():
            return {}
            
        try:
            contents = meta_path.read_text(encoding="utf-8")
            data = yaml.safe_load(contents)
            if not isinstance(data, dict):
                return {}
                
            res = {}
            
            # Interface
            if "interface" in data and isinstance(data["interface"], dict):
                iface = data["interface"]
                res["interface"] = SkillInterface(
                    display_name=iface.get("display_name"),
                    short_description=iface.get("short_description"),
                    icon_small=iface.get("icon_small"),
                    icon_large=iface.get("icon_large"),
                    brand_color=iface.get("brand_color"),
                    default_prompt=iface.get("default_prompt")
                )
            
            # Dependencies
            if "dependencies" in data and isinstance(data["dependencies"], dict):
                deps = data["dependencies"]
                tools = []
                for tool_data in deps.get("tools", []):
                    if isinstance(tool_data, dict):
                        tools.append(SkillToolDependency(
                            kind=tool_data.get("type", ""),
                            value=tool_data.get("value", ""),
                            description=tool_data.get("description"),
                            transport=tool_data.get("transport"),
                            command=tool_data.get("command"),
                            url=tool_data.get("url")
                        ))
                res["dependencies"] = SkillDependencies(tools=tools)
                
            # Policy
            if "policy" in data and isinstance(data["policy"], dict):
                pol = data["policy"]
                res["policy"] = SkillPolicy(
                    allow_implicit_invocation=pol.get("allow_implicit_invocation"),
                    products=pol.get("products", [])
                )
                
            return res
        except Exception as e:
            logger.warning(f"Failed to load skill metadata {meta_path}: {e}")
            return {}

    def resolve_explicit_mentions(self, text: str) -> List[SkillMetadata]:
        """Find skills explicitly mentioned via $name."""
        mentions = re.findall(r'\$([a-zA-Z0-9_\-:]+)', text)
        results = []
        seen = set()
        
        for m in mentions:
            if m in seen:
                continue
            if m in self._skills:
                results.append(self._skills[m])
                seen.add(m)
        return results

# ---------------------------------------------------------------------------
# Compatibility / Functional Shims
# ---------------------------------------------------------------------------

_manager = SkillsManager()

async def resolve_mentioned_skills(text: str, cwd: Optional[str]) -> List[SkillMetadata]:
    """Compatibility shim for existing agent.py calls."""
    # This now uses the manager which has much deeper knowledge
    if not _manager._skills:
        await _manager.reload(cwd)
    return _manager.resolve_explicit_mentions(text)

def extract_mentioned_skills(text: str) -> set[str]:
    """Compatibility shim."""
    matches = re.findall(r'\$([a-zA-Z0-9_\-:]+)', text)
    common_env_vars = {
        "PATH", "HOME", "USER", "SHELL", "PWD", "TMPDIR",
        "TEMP", "TMP", "LANG", "TERM", "XDG_CONFIG_HOME"
    }
    return {m for m in matches if m.upper() not in common_env_vars}
