"""
Irodori-TTS Enhanced: Configuration Manager (config_manager.py)
設定ファイル (irodori_config.json) の読み込み、保存、初期値管理を行う独立モジュール。
"""

import copy
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = REPO_ROOT / "irodori_config.json"


# 出荷時推奨初期値マスター（不変定義）
SYSTEM_DEFAULT_CONFIG: Dict[str, Any] = {
    "tail_fade_enabled": False,
    "tail_margin_seconds": 0.25,
    "trim_threshold": 0.001,
    "trim_margin_ms": 20,
    "pad_silence_front_sec": 0.0,
    "pad_silence_back_sec": 0.0,
    "merge_silence_front_sec": 0.0,
    "merge_silence_sec": 0.5,
    "merge_silence_back_sec": 0.0,
    "checkpoint": "Aratako/Irodori-TTS-v4.1-Small",
    "model_device": "cuda",
    "model_precision": "fp32",
    "codec_device": "cuda",
    "codec_precision": "fp32",
    "seconds_raw": "",
    "duration_scale": 1.0,
    "num_steps": 40,
    "num_candidates": 1,
    "seed_raw": "",
    "t_schedule_mode": "linear",
    "sway_coeff": -1.0,
    "cfg_guidance_mode": "independent",
    "cfg_scale_text": 3.0,
    "cfg_scale_caption": 3.0,
    "cfg_scale_speaker": 5.0,
    "cfg_scale_raw": "",
    "cfg_min_t": 0.5,
    "cfg_max_t": 1.0,
    "context_kv_cache": True,
    "truncation_factor_raw": "",
    "rescale_k_raw": "",
    "rescale_sigma_raw": "",
    "speaker_kv_scale_raw": "",
    "speaker_kv_min_t_raw": "0.9",
    "speaker_kv_max_layers_raw": "",
    "max_text_len_raw": "",
    "max_caption_len_raw": "",
    "lora_adapter_raw": "",
    "output_dir": "outputs",
    "filename_pattern": "%date%_%time%_%filename%",
    "gemini_api_key": "",
    "gemini_model": "",
    "ollama_model": "",
    "llm_mode": "Gemini API",
    "llm_type": "Gemini API",
    "text": "",
    "caption": "",
    "active_speaker_tab": "tab_speaker_embed",
    "speaker_embed_dropdown_1": "",
    "speaker_embed_dropdown_2": "",
    "dialogue_active": False,
    "dialogue_extract_quotes": True,
    "dialogue_lines": [],
    "accordion_open": {
        "audio_processing": False,
        "model_control": False,
        "duration_speed": False,
        "sampling": False,
        "advanced": False,
        "output_settings": False,
        "llm_settings": False,
        "dialogue_lines": True,
    },
}

def load_defaults() -> Dict[str, Any]:
    """出荷時推奨初期値マスターのディープコピーを返す。UIコンポーネントの初期ロック値として使用。"""
    return copy.deepcopy(SYSTEM_DEFAULT_CONFIG)

def load_saved_config() -> Dict[str, Any]:
    """irodori_config.json の 'saved' セクションから保存済み設定を読み込む。
    欠落しているキーがあれば出荷時推奨初期値で自動補完して返す。
    """
    merged = copy.deepcopy(SYSTEM_DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    saved_data = data.get("saved", data) if "saved" in data else data
                    if isinstance(saved_data, dict):
                        for k, v in saved_data.items():
                            if k == "accordion_open" and isinstance(v, dict):
                                merged["accordion_open"].update(v)
                            else:
                                merged[k] = v
                    return merged
        except Exception as e:
            print(f"[Config Warning] Failed to read saved config from {CONFIG_PATH}: {e}")
    return merged

def save_config(saved_dict: Dict[str, Any]) -> None:
    """指定された設定辞書を 'saved' セクションに格納し、'defaults' と合わせた2系統構造でアトミック保存する。"""
    tmp_path: Path | None = None
    try:
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        data_to_write = {
            "defaults": SYSTEM_DEFAULT_CONFIG,
            "saved": saved_dict,
        }
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=CONFIG_PATH.parent,
            prefix=f".{CONFIG_PATH.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            json.dump(data_to_write, f, indent=4, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, CONFIG_PATH)
        tmp_path = None
    except Exception as e:
        print(f"[Config Error] Failed to save config to {CONFIG_PATH}: {e}")
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

# 後方互換用エイリアス
load_config = load_saved_config

def get_config_value(key: str, default: Any = None) -> Any:
    """特定の設定キーの保存値を安全に取得する。"""
    cfg = load_saved_config()
    return cfg.get(key, default)
