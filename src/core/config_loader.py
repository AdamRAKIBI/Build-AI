import configparser
import os
import sys
from pathlib import Path
from typing import Any

class ConfigLoader:
    """Enhanced configuration loader with absolute path resolution and universal env injection"""
    
    # Define required configuration for validation
    REQUIRED_SECTIONS = {
        "paths": ["raw_data_dir", "metadata_dir", "chunks_dir", "lemmas_dir"],
        "embeddings": ["model_name", "device"],
        "mistral": ["api_key"],
        "mongodb": ["uri", "db_name"],
    }
    
    def __init__(self, config_filename: str = "config.ini"):
        self.config = configparser.ConfigParser(interpolation=None)
        
        # --- 1. SMART PATH RESOLUTION ---
        current_file = Path(__file__).resolve()
        # Go up 3 levels to find project root (src/core/ -> src/ -> root)
        project_root = current_file.parent.parent.parent
        self.project_root = project_root
        
        # Handle Environment specific configs (e.g., config.development.ini)
        env = os.getenv("BTP_ENV", "development")
        if config_filename == "config.ini" and env != "development":
            potential_file = f"config.{env}.ini"
            if (project_root / potential_file).exists():
                config_filename = potential_file
        
        self.config_path = project_root / config_filename
        
        # Fallback: Check CWD
        if not self.config_path.exists():
            cwd_path = Path(os.getcwd()) / config_filename
            if cwd_path.exists():
                self.config_path = cwd_path

        print(f"📂 ConfigLoader loading: {self.config_path}")

        if not self.config_path.exists():
            raise FileNotFoundError(
                f"❌ CRITICAL: Configuration file not found at: {self.config_path}\n"
                f"   Please make sure '{config_filename}' is in the project root."
            )
            
        # --- 2. READ THE FILE ---
        self.config.read(str(self.config_path), encoding="utf-8")

        # --- 3. UNIVERSAL ENVIRONMENT INJECTION ---
        # We inject EVERY key found in config.ini into os.environ.
        # This ensures Agno, LangChain, Phidata, etc. can all find what they need automatically.

        # Map config sections to standard Environment Variable names
        env_mappings = {
            ("mistral", "api_key"): "MISTRAL_API_KEY",
            ("groq", "api_key"): "GROQ_API_KEY",
            ("huggingface", "api_key"): "HUGGINGFACE_API_TOKEN", # Note: Some libs use HF_TOKEN
            ("openai", "api_key"): "OPENAI_API_KEY",             # For future use
            ("anthropic", "api_key"): "ANTHROPIC_API_KEY",       # For future use
            ("google", "api_key"): "GOOGLE_API_KEY",             # For Gemini/Vertex
            ("cohere", "api_key"): "COHERE_API_KEY",             # For future use
        }

        injected_count = 0
        for (section, key), env_var_name in env_mappings.items():
            # Try to get value without crashing if section is missing
            try:
                value = self.get(section, key)
                # Only inject if it exists and isn't a placeholder
                if value and not value.startswith("your_") and value.strip() != "":
                    os.environ[env_var_name] = value
                    
                    # Also set alternate names if needed (e.g. HF_TOKEN vs HUGGINGFACE_API_TOKEN)
                    if env_var_name == "HUGGINGFACE_API_TOKEN":
                        os.environ["HF_TOKEN"] = value
                        
                    injected_count += 1
            except Exception:
                continue

        # Disable LangChain tracing to prevent "Unauthorized" URL errors unless explicitly enabled
        if "LANGCHAIN_TRACING_V2" not in os.environ:
            os.environ["LANGCHAIN_TRACING_V2"] = "false"
        
        print(f"💉 Injected {injected_count} API keys into system environment.")
        # ---------------------------------------

        self.validate_config()
        self.ensure_directories()

    def get(self, section: str, key: str, fallback: Any = None) -> str:
        """Get config value, checking environment variables first"""
        env_key = f"BTP_{section.upper()}_{key.upper()}"
        env_value = os.getenv(env_key)
        
        if env_value is not None:
            return env_value
        
        try:
            return self.config.get(section, key, fallback=fallback)
        except (configparser.NoSectionError, configparser.NoOptionError):
            return fallback

    def getint(self, section: str, key: str, fallback: int = 0) -> int:
        value = self.get(section, key)
        if value is not None:
            try:
                return int(value)
            except (ValueError, TypeError):
                return fallback
        return fallback
    
    def resolve(self, value) -> Path:
        """Absolute path for `value`: kept as is if already absolute,
        otherwise anchored on the folder holding config.ini (the project
        root) - never on the current working directory, so the code works
        whatever folder it is launched from or renamed to."""
        path_obj = Path(value)
        if not path_obj.is_absolute():
            path_obj = self.config_path.parent / path_obj
        return path_obj.resolve()

    def get_path(self, section: str, key: str, fallback=None) -> Path:
        val = self.get(section, key) or fallback
        if not val:
            return self.config_path.parent
        return self.resolve(val)
    
    def getfloat(self, section: str, key: str, fallback=None):
        value = self.get(section, key)
        if value is not None:
            try:
                return float(value)
            except (ValueError, TypeError):
                return fallback
        return fallback

    def getboolean(self, section: str, key: str, fallback: bool = False) -> bool:
        """Get boolean config value, parsing common string representations"""
        val = self.get(section, key)
        if val is None:
            return fallback
        
        if isinstance(val, bool):
            return val
            
        normalized = str(val).lower().strip()
        if normalized in ('true', 'yes', 'on', '1'):
            return True
        if normalized in ('false', 'no', 'off', '0'):
            return False
            
        return fallback

    def getlist(self, section: str, key: str) -> list[str]:
        """
        One value per line. Leading/trailing whitespace is stripped, and
        so are a matching pair of wrapping quote characters (' or ") on
        each line — configparser has no special handling for quotes, so
        `"some value"` would otherwise come back as the literal 8-plus-
        character string including the quote marks themselves, not the
        quoted text alone. Only a genuinely matching pair is stripped
        (line starts AND ends with the same quote character) so a value
        that legitimately contains a stray quote isn't silently mangled.
        """
        value = self.get(section, key)
        if not value:
            return []

        result = []
        for line in value.split('\n'):
            line = line.strip()
            if not line:
                continue
            if len(line) >= 2 and line[0] == line[-1] and line[0] in ('"', "'"):
                line = line[1:-1].strip()
            if line:
                result.append(line)
        return result

    def validate_config(self):
        missing = []
        for section, keys in self.REQUIRED_SECTIONS.items():
            if not self.config.has_section(section):
                has_env_vars = any(
                    os.getenv(f"BTP_{section.upper()}_{key.upper()}")
                    for key in keys
                )
                if not has_env_vars:
                    missing.append(f"Missing section: [{section}]")
            else:
                for key in keys:
                    has_in_config = self.config.has_option(section, key)
                    has_in_env = os.getenv(f"BTP_{section.upper()}_{key.upper()}") is not None
                    
                    if not has_in_config and not has_in_env:
                        missing.append(f"Missing key: {section}.{key}")
        
        if missing:
            raise ValueError(
                f"Invalid configuration. Missing required settings:\n" + 
                "\n".join(f"  - {m}" for m in missing) +
                "\n\nTip: You can set these via environment variables (e.g., BTP_MISTRAL_API_KEY)"
            )

    def ensure_directories(self):
        paths = ["raw_data_dir", "metadata_dir", "chunks_dir", "lemmas_dir"]
        for p in paths:
            try:
                path = self.get_path("paths", p)
                if not path.exists():
                    print(f"📁 Creating directory: {path}")
                    path.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                print(f"⚠️ Warning: Could not create directory for {p}: {e}")

# Global singleton instance
try:
    CONFIG = ConfigLoader()
except FileNotFoundError as e:
    print(e)
    sys.exit(1)
except Exception as e:
    print(f"❌ Configuration Error: {e}")
    sys.exit(1)