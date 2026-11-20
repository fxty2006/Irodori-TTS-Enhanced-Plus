from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# Ensure repo-relative cache/temp dirs before Gradio imports temporary-dir defaults.
from speaker_inversion_pipeline import (
    ALL_PREVIEW_PRESET_KEYS,
    BUILTIN_PREVIEW_TEXT_PRESETS,
    DEFAULT_BASE_MODEL_REPO,
    DEFAULT_EXPORT_PATTERN,
    DEFAULT_PREVIEW_PRESET_KEY,
    DEFAULT_SI_CONFIG_PATH,
    TABLE_HEADERS,
    TRAINING_MANAGER,
    available_devices,
    clear_project_working_data,
    console_log,
    discover_local_base_checkpoints,
    ensure_runtime_env,
    export_named_speaker_checkpoint,
    format_environment_status_md,
    get_allowed_paths,
    get_project_dirs,
    ingest_media_files,
    inspect_environment,
    is_custom_preview_preset,
    list_speaker_checkpoints,
    load_dataset_state,
    load_si_config,
    normalize_table_rows,
    precisions_for_device,
    prepare_dataset_and_latents,
    preview_export_speaker_path,
    reset_si_config_section,
    resolve_preview_preset_text,
    resolve_project_checkpoint_path,
    save_custom_preview_preset,
    save_dataset_state,
    save_si_saved_config,
    scan_folder_media,
    synthesize_preview,
    transcribe_project_rows,
)

ensure_runtime_env()

import gradio as gr
from irodori_tts.inference_runtime import clear_cached_runtime, default_runtime_device
from ui_components import load_theme_css

EXTRA_SI_CSS = """
.si-status-badge {
    font-weight: 700;
    padding: 8px 12px;
    border-radius: 6px;
}
.si-hidden-btn {
    display: none !important;
}
"""

PREVIEW_TEXT_PRESETS = BUILTIN_PREVIEW_TEXT_PRESETS
PREVIEW_PRESET_CHOICES = list(ALL_PREVIEW_PRESET_KEYS)
DEFAULT_PREVIEW_PRESET = DEFAULT_PREVIEW_PRESET_KEY


def _make_exec_confirm_js(message: str, exec_elem_id: str) -> str:
    """Run window.confirm and trigger a hidden Gradio button click only on acceptance."""
    return (
        "() => {\n"
        f"  if (!window.confirm({json.dumps(message, ensure_ascii=False)})) return;\n"
        f"  const host = document.getElementById({json.dumps(exec_elem_id)});\n"
        "  const btn = host && (host.tagName === 'BUTTON' ? host : host.querySelector('button'));\n"
        "  if (btn) btn.click();\n"
        "}"
    )


def _coerce_uploaded_paths(uploaded_files: object) -> list[Path]:
    if not uploaded_files:
        return []
    items = uploaded_files if isinstance(uploaded_files, (list, tuple)) else [uploaded_files]
    paths: list[Path] = []
    for item in items:
        candidate = None
        if isinstance(item, str):
            candidate = item.strip()
        elif isinstance(item, dict):
            candidate = item.get("path") or item.get("name")
        else:
            candidate = getattr(item, "name", None)
        if candidate:
            p = Path(str(candidate))
            if p.is_file():
                paths.append(p)
    return paths


def _select_folder_dialog(current_dir: str) -> str:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(
            title="音声・動画フォルダを選択",
            initialdir=current_dir if current_dir and Path(current_dir).is_dir() else None,
        )
        root.destroy()
        return selected if selected else current_dir
    except Exception:
        return current_dir


def _project_paths_summary(project_name: str) -> str:
    dirs = get_project_dirs(project_name)
    return (
        f"📂 データ保存先: `{dirs['data_dir']}` / "
        f"💾 出力先: `{dirs['output_dir']}`"
    )


def _format_training_status_badge(status: str, pid: int | None, rc: int | None) -> str:
    labels = {
        "idle": "⚪ 待機中 (Idle)",
        "running": f"🟢 学習実行中 (PID: {pid})",
        "completed": "🔵 学習完了 (Completed / exit=0)",
        "stopped": f"🟡 安全停止 (Stopped / exit={rc})",
        "failed": f"🔴 エラー終了 (Failed / exit={rc})",
    }
    return f"**状態**: {labels.get(status, status)}"


def build_ui() -> gr.Blocks:
    env_info = inspect_environment()
    initial_env_md = format_environment_status_md(env_info)
    base_choices = discover_local_base_checkpoints()
    dev_choices = available_devices()
    si_cfg = load_si_config(
        env_info=env_info,
        base_choices=base_choices,
        dev_choices=dev_choices,
        preview_presets=PREVIEW_TEXT_PRESETS,
        default_preview_preset=DEFAULT_PREVIEW_PRESET,
        default_preview_text=PREVIEW_TEXT_PRESETS[DEFAULT_PREVIEW_PRESET],
    )
    saved_cfg = si_cfg["saved"]
    init_project = str(saved_cfg["project_name"])
    init_preset = str(saved_cfg["preview_preset"])
    init_is_custom_preset = is_custom_preview_preset(init_preset)
    last_selected_preset = [init_preset]
    init_base = str(saved_cfg["base_model_source"])
    if init_base and init_base not in base_choices:
        base_choices = [init_base, *base_choices]
    init_preview_dev = str(saved_cfg["preview_device"])
    prec_choices = precisions_for_device(init_preview_dev)
    init_rows, init_msg = load_dataset_state(init_project)
    init_ckpts, init_ckpt_paths = list_speaker_checkpoints(init_project)
    init_ckpt_names = [row[0] for row in init_ckpts]
    init_selected_name = init_ckpt_names[0] if init_ckpt_names else None
    init_selected_full = init_ckpt_paths[0] if init_ckpt_paths else ""
    init_export_preview = preview_export_speaker_path(
        init_project,
        init_selected_name,
        str(saved_cfg["export_pattern"]),
    )
    initially_running = TRAINING_MANAGER.is_running()

    with gr.Blocks(title="Irodori-TTS Speaker Inversion Studio") as demo:
        selected_row_state = gr.State(value=None)

        gr.Markdown("# 🧬 Irodori-TTS Speaker Inversion Studio（Speaker Embedding 作成専用 WebUI）")
        gr.Markdown(
            "複数話者用の `*.speaker.safetensors` 作成を 4 ステップで支援します。"
            "本番推論 WebUI（ポート 7860）とは完全独立（ポート 7861）で動作します。"
        )

        # --- Common Header / Project Settings ---
        with gr.Accordion("⚙️ プロジェクト設定 ＆ 環境ステータス / 対応形式仕様", open=True, elem_classes=["custom-accordion-box"]):
            with gr.Row():
                project_name = gr.Textbox(
                    label="話者プロジェクト名",
                    value=init_project,
                    info="半角英数・日本語可（危険文字は自動サニタイズ）。出力先ディレクトリ名に使用されます。",
                    scale=2,
                )
                reload_project_btn = gr.Button("📁 プロジェクト読込 / 新規作成", variant="secondary", scale=1)
                refresh_env_btn = gr.Button("🔄 環境ステータス再確認", variant="secondary", scale=1)
                reset_all_btn = gr.Button("🔄 全設定を初期値に戻す", variant="stop", scale=1)
            project_paths_md = gr.Markdown(value=_project_paths_summary(init_project))
            env_status_md = gr.Markdown(value=initial_env_md)

        # --- Step 1 ---
        with gr.Accordion("Step 1: 音声・動画ファイルの配置 ＆ 文字起こし（anime-whisper）＆ 編集", open=True, elem_classes=["custom-accordion-box"]):
            with gr.Row():
                upload_files = gr.File(
                    label="音声・動画ファイルをドラッグ＆ドロップ（.wav/.flac/.ogg 直接、.mp3/.m4a/.mp4 等は FFmpeg 自動変換）",
                    file_count="multiple",
                    type="filepath",
                    scale=2,
                )
                with gr.Column(scale=1):
                    folder_input = gr.Textbox(
                        label="ローカルフォルダ一括読込パス",
                        value=str(saved_cfg["folder_input"]),
                        placeholder="例: D:\\Voices\\TargetSpeaker",
                    )
                    with gr.Row():
                        browse_folder_btn = gr.Button("📂 フォルダ選択", variant="secondary")
                        scan_folder_btn = gr.Button("📥 フォルダ読込", variant="secondary")

            with gr.Row():
                transcribe_missing_btn = gr.Button("🎙️ 未入力行のみ文字起こし (anime-whisper)", variant="primary")
                transcribe_all_btn = gr.Button("🔁 全採用行を再文字起こし (anime-whisper)", variant="secondary")
                save_table_btn = gr.Button("💾 テーブル編集を保存", variant="secondary")
                clear_rows_btn = gr.Button("🗑️ 一覧＆作業データをクリア", variant="stop")

            dataset_table = gr.Dataframe(
                headers=TABLE_HEADERS,
                datatype=["bool", "str", "number", "str", "str"],
                value=init_rows,
                interactive=True,
                column_count=(5, "fixed"),
                wrap=True,
                label="音声クリップ一覧（行をクリックすると下のプレイヤーで試聴・編集できます）",
            )

            with gr.Row():
                selected_file_label = gr.Textbox(
                    label="選択中のファイル",
                    value="（表の行をクリックしてください）",
                    interactive=False,
                    scale=1,
                )
                preview_audio_input = gr.Audio(
                    label="選択行の音声プレビュー",
                    type="filepath",
                    interactive=False,
                    scale=2,
                )
            with gr.Row():
                quick_edit_text = gr.Textbox(
                    label="選択行の文字起こし微修正欄（表セルでの直接編集も可）",
                    lines=2,
                    scale=4,
                )
                apply_quick_edit_btn = gr.Button("↩️ 修正テキストを表へ反映＆保存", variant="secondary", scale=1)

            step1_status = gr.Textbox(label="Step 1 実行ログ", value=init_msg, lines=4, interactive=False)

        # --- Step 2 ---
        with gr.Accordion("Step 2: source.jsonl 作成 ＆ DACVAE Latent 前処理", open=True, elem_classes=["custom-accordion-box"]):
            with gr.Row():
                use_loudness_norm = gr.Checkbox(
                    label="ラウドネス正規化 (-16.0 dB / audiotools 使用) を有効にする",
                    value=bool(saved_cfg["use_loudness_norm"]),
                    info="audiotools 未導入環境では OFF にしてください。",
                    scale=2,
                )
                prepare_btn = gr.Button("⚙️ source.jsonl 生成 ＆ DACVAE Latent 作成", variant="primary", scale=2)
            step2_status = gr.Textbox(label="Step 2 前処理ステータス", lines=6, interactive=False)

        # --- Step 3 ---
        with gr.Accordion("Step 3: Speaker Inversion 学習実行（train.py）", open=True, elem_classes=["custom-accordion-box"]):
            with gr.Row():
                base_model_source = gr.Dropdown(
                    label="ベースモデル（v4.1-Small / v4-Small RF 学習用・カスタムパス/HF Repo入力可）",
                    choices=base_choices,
                    value=init_base,
                    allow_custom_value=True,
                    scale=2,
                )
                config_path_box = gr.Textbox(
                    label="学習設定 YAML",
                    value=str(saved_cfg["config_path"]),
                    scale=1,
                )
                init_embed_box = gr.Textbox(
                    label="継続学習用 初期 .speaker.safetensors（任意）",
                    value=str(saved_cfg["init_embed_path"]),
                    placeholder="新規学習時は空欄のまま",
                    scale=1,
                )

            with gr.Row():
                max_steps_num = gr.Number(label="max_steps（総学習ステップ数）", value=int(saved_cfg["max_steps"]), precision=0)
                save_every_num = gr.Number(label="save_every（保存間隔）", value=int(saved_cfg["save_every"]), precision=0)
                learning_rate_num = gr.Number(label="learning_rate", value=float(saved_cfg["learning_rate"]))
                si_tokens_num = gr.Number(label="speaker_inversion_tokens", value=int(saved_cfg["si_tokens"]), precision=0)

            with gr.Row():
                batch_size_num = gr.Number(
                    label="batch_size（低VRAM時は 4 推奨 / 24GB+時は 8〜16 可）",
                    value=int(saved_cfg["batch_size"]),
                    precision=0,
                )
                grad_accum_num = gr.Number(label="gradient_accumulation_steps", value=int(saved_cfg["grad_accum"]), precision=0)
                num_workers_num = gr.Number(
                    label="num_workers（Windows 安定推奨値: 0）",
                    value=int(saved_cfg["num_workers"]),
                    precision=0,
                )
                train_precision = gr.Dropdown(
                    label="計算精度 (precision)",
                    choices=["bf16", "fp32"],
                    value=str(saved_cfg["train_precision"]),
                )
                train_seed_num = gr.Number(label="seed", value=int(saved_cfg["train_seed"]), precision=0)

            with gr.Row():
                start_train_btn = gr.Button("🚀 学習開始 (train.py)", variant="primary")
                stop_train_btn = gr.Button(
                    "⏹️ 安全停止（プロセスツリー終了）",
                    variant="stop",
                    interactive=initially_running,
                )
                refresh_train_btn = gr.Button("🔄 状態・ログ手動更新", variant="secondary")
                reset_step3_btn = gr.Button("🔄 学習設定を初期値に戻す", variant="stop")

            train_status_md = gr.Markdown(value=_format_training_status_badge("idle", None, None))
            train_log_box = gr.Textbox(label="学習ログ（実行中は2秒ごとに自動更新）", lines=14, interactive=False)
            train_eta_box = gr.Textbox(
                label="📊 学習進捗・残り推定時間（250 step 区間基準）",
                value="待機中（学習開始後に進捗率と終了予測を表示します）",
                lines=2,
                interactive=False,
            )
            train_timer = gr.Timer(value=2.0, active=initially_running)

        # --- Step 4 ---
        with gr.Accordion("Step 4: 成果物（.speaker.safetensors）確認 ＆ 簡易試聴テスト ＆ 固有名保存", open=True, elem_classes=["custom-accordion-box"]):
            with gr.Row():
                refresh_ckpt_btn = gr.Button("🔄 生成済み埋め込み一覧を更新", variant="secondary", scale=1)
                copy_path_box = gr.Textbox(
                    label="本番推論 WebUI（「🧬 Speaker Embedding」タブ）へ貼付用フルパス",
                    value=init_selected_full,
                    interactive=False,
                    info="run_irodori_enhanced_plus_webui.bat（ポート 7860）の「🧬 Speaker Embedding」タブへ貼り付けて使用できます。",
                    scale=3,
                )
            ckpt_table = gr.Dataframe(
                headers=["ファイル名", "テンソル形状", "サイズ", "更新日時", "検証ステータス"],
                datatype=["str", "str", "str", "str", "str"],
                value=init_ckpts,
                interactive=False,
                label="outputs/speaker_inversion/<話者名>/ 内ファイル一覧（行をクリックすると下の試聴・エクスポート対象が切り替わります）",
            )

            gr.Markdown("### 🔊 簡易試聴テスト（比較用）")
            with gr.Row():
                selected_ckpt_dropdown = gr.Dropdown(
                    label="対象チェックポイント（上の表クリックでも連動）",
                    choices=init_ckpt_names,
                    value=init_selected_name,
                    scale=2,
                )
                preview_preset_dropdown = gr.Dropdown(
                    label="📝 試聴テキストプリセット（標準4種＋カスタム5枠）",
                    choices=PREVIEW_PRESET_CHOICES,
                    value=init_preset,
                    scale=2,
                )
                save_custom_preset_btn = gr.Button(
                    "💾 選択中カスタム枠へ保存",
                    variant="secondary",
                    interactive=init_is_custom_preset and not initially_running,
                    scale=1,
                )

            with gr.Row():
                preview_text_box = gr.Textbox(
                    label="簡易試聴テキスト（Seed固定でチェックポイント比較推奨）",
                    value=str(saved_cfg["preview_text"]),
                    lines=2,
                    scale=3,
                )
                preview_caption_box = gr.Textbox(
                    label="Caption（任意・感情等）",
                    value=str(saved_cfg["preview_caption"]),
                    placeholder="任意（空欄可）",
                    lines=2,
                    scale=1,
                )
            with gr.Row():
                preview_device = gr.Dropdown(label="試聴デバイス", choices=dev_choices, value=init_preview_dev)
                preview_precision = gr.Dropdown(label="試聴精度", choices=prec_choices, value=str(saved_cfg["preview_precision"]))
                preview_steps = gr.Number(label="Num Steps", value=int(saved_cfg["preview_steps"]), precision=0)
                preview_seed = gr.Textbox(label="Seed (比較時は固定例: 42)", value=str(saved_cfg["preview_seed"]))
            with gr.Row():
                run_preview_btn = gr.Button("🔊 簡易試聴テスト実行", variant="primary")
                unload_preview_btn = gr.Button("🧹 試聴モデル VRAM 解放", variant="secondary")
                reset_step4_btn = gr.Button("🔄 試聴・保存設定を初期値に戻す", variant="stop")

            with gr.Row():
                preview_out_audio = gr.Audio(label="簡易試聴出力", type="filepath", interactive=False, scale=1)
                preview_status_box = gr.Textbox(label="試聴ログ", lines=5, interactive=False, scale=2)

            gr.Markdown("### 💾 選択チェックポイントを固有名で保存（`models/speakers/` 固定ベース）")
            with gr.Row():
                export_pattern_box = gr.Textbox(
                    label="保存先プリフィックス / ファイル名パターン（models/speakers/ 以下）",
                    value=str(saved_cfg["export_pattern"]),
                    info="使用可能変数: %話者名% / %speaker% / %project% / %date% / %time% / %step% / %ckpt% （拡張子 .speaker.safetensors 自動付与）",
                    scale=2,
                )
                export_preview_box = gr.Textbox(
                    label="保存先プレビュー（models/speakers/ 基準）",
                    value=init_export_preview,
                    interactive=False,
                    scale=2,
                )
            with gr.Row():
                export_ckpt_btn = gr.Button("💾 選択チェックポイントを固有名で保存", variant="primary", scale=1)
                export_status_box = gr.Textbox(
                    label="固有名保存ログ",
                    lines=2,
                    interactive=False,
                    scale=3,
                )

        exec_reset_all_btn = gr.Button("exec_reset_all", elem_id="si_exec_reset_all", elem_classes=["si-hidden-btn"])
        exec_reset_step3_btn = gr.Button("exec_reset_step3", elem_id="si_exec_reset_step3", elem_classes=["si-hidden-btn"])
        exec_reset_step4_btn = gr.Button("exec_reset_step4", elem_id="si_exec_reset_step4", elem_classes=["si-hidden-btn"])
        exec_clear_rows_btn = gr.Button("exec_clear_rows", elem_id="si_exec_clear_rows", elem_classes=["si-hidden-btn"])

        ALL_CONTROLS = [
            project_name,
            reload_project_btn,
            refresh_env_btn,
            reset_all_btn,
            upload_files,
            folder_input,
            browse_folder_btn,
            scan_folder_btn,
            transcribe_missing_btn,
            transcribe_all_btn,
            save_table_btn,
            clear_rows_btn,
            dataset_table,
            quick_edit_text,
            apply_quick_edit_btn,
            use_loudness_norm,
            prepare_btn,
            base_model_source,
            config_path_box,
            init_embed_box,
            max_steps_num,
            save_every_num,
            learning_rate_num,
            si_tokens_num,
            batch_size_num,
            grad_accum_num,
            num_workers_num,
            train_precision,
            train_seed_num,
            start_train_btn,
            stop_train_btn,
            refresh_train_btn,
            reset_step3_btn,
            refresh_ckpt_btn,
            selected_ckpt_dropdown,
            preview_preset_dropdown,
            save_custom_preset_btn,
            preview_text_box,
            preview_caption_box,
            preview_device,
            preview_precision,
            preview_steps,
            preview_seed,
            run_preview_btn,
            unload_preview_btn,
            reset_step4_btn,
            export_pattern_box,
            export_ckpt_btn,
        ]

        def _load_current_si_cfg() -> dict[str, dict[str, Any]]:
            return load_si_config(
                preview_presets=PREVIEW_TEXT_PRESETS,
                default_preview_preset=DEFAULT_PREVIEW_PRESET,
                default_preview_text=PREVIEW_TEXT_PRESETS[DEFAULT_PREVIEW_PRESET],
            )

        def _save_si_partial(updates: dict[str, Any]) -> None:
            try:
                save_si_saved_config(updates, preview_presets=PREVIEW_TEXT_PRESETS)
            except Exception as exc:
                console_log(f"[Config][WARN] 設定保存エラー: {exc}")

        def _config_overrides_for_all(saved: dict[str, Any]) -> dict[int, dict[str, Any]]:
            p_dev = str(saved["preview_device"])
            p_precs = precisions_for_device(p_dev)
            bases = discover_local_base_checkpoints()
            saved_base = str(saved["base_model_source"])
            if saved_base and saved_base not in bases:
                bases = [saved_base, *bases]
            return {
                id(project_name): {"value": str(saved["project_name"])},
                id(folder_input): {"value": str(saved["folder_input"])},
                id(use_loudness_norm): {"value": bool(saved["use_loudness_norm"])},
                id(base_model_source): {"choices": bases, "value": saved_base},
                id(config_path_box): {"value": str(saved["config_path"])},
                id(init_embed_box): {"value": str(saved["init_embed_path"])},
                id(max_steps_num): {"value": int(saved["max_steps"])},
                id(save_every_num): {"value": int(saved["save_every"])},
                id(learning_rate_num): {"value": float(saved["learning_rate"])},
                id(si_tokens_num): {"value": int(saved["si_tokens"])},
                id(batch_size_num): {"value": int(saved["batch_size"])},
                id(grad_accum_num): {"value": int(saved["grad_accum"])},
                id(num_workers_num): {"value": int(saved["num_workers"])},
                id(train_precision): {"value": str(saved["train_precision"])},
                id(train_seed_num): {"value": int(saved["train_seed"])},
                id(preview_preset_dropdown): {"value": str(saved["preview_preset"])},
                id(preview_text_box): {"value": str(saved["preview_text"])},
                id(preview_caption_box): {"value": str(saved["preview_caption"])},
                id(preview_device): {"value": p_dev},
                id(preview_precision): {"choices": p_precs, "value": str(saved["preview_precision"])},
                id(preview_steps): {"value": int(saved["preview_steps"])},
                id(preview_seed): {"value": str(saved["preview_seed"])},
                id(export_pattern_box): {"value": str(saved["export_pattern"])},
            }

        def _ui_lock_updates(
            mode: str,
            overrides: dict[int, dict[str, Any]] | None = None,
        ) -> list[Any]:
            updates: list[Any] = []
            ov = overrides or {}
            for comp in ALL_CONTROLS:
                if mode == "idle":
                    if comp is stop_train_btn:
                        inter = False
                    elif comp is save_custom_preset_btn:
                        inter = is_custom_preview_preset(last_selected_preset[0])
                    else:
                        inter = True
                elif mode == "training":
                    inter = comp in (stop_train_btn, refresh_train_btn)
                else:
                    inter = False
                extra = ov.get(id(comp), {})
                updates.append(gr.update(interactive=inter, **extra))
            return updates

        def _resolve_ckpt_selection(
            proj: str,
            current_name: str | None,
        ) -> tuple[list[list[str]], list[str], str | None, str]:
            ckpts, ckpt_paths = list_speaker_checkpoints(proj)
            ckpt_names = [row[0] for row in ckpts]
            chosen_name = current_name if (current_name in ckpt_names) else (ckpt_names[0] if ckpt_names else None)
            chosen_full = resolve_project_checkpoint_path(proj, chosen_name) if chosen_name else ""
            if not chosen_full and ckpt_paths:
                chosen_full = ckpt_paths[0]
            return ckpts, ckpt_names, chosen_name, chosen_full

        def _preserve_ckpt_selection(
            proj: str,
            current_name: str | None,
            export_pat: str | None = None,
        ) -> tuple[list[list[str]], dict[str, Any], str, str]:
            ckpts, ckpt_names, chosen_name, chosen_full = _resolve_ckpt_selection(proj, current_name)
            exp_prev = preview_export_speaker_path(proj, chosen_name, export_pat)
            return ckpts, gr.Dropdown(choices=ckpt_names, value=chosen_name), chosen_full, exp_prev

        # --- Event handlers ---
        def _on_page_load(current_ckpt: str | None):
            snap = TRAINING_MANAGER.snapshot()
            still_running = snap.status == "running" and TRAINING_MANAGER.is_running()
            cfg = _load_current_si_cfg()
            saved = cfg["saved"]
            last_selected_preset[0] = str(saved["preview_preset"])
            proj = str(saved["project_name"])
            rows, msg = load_dataset_state(proj)
            ckpts, ckpt_names, chosen_name, chosen_full = _resolve_ckpt_selection(proj, current_ckpt)
            exp_prev = preview_export_speaker_path(proj, chosen_name, str(saved["export_pattern"]))
            ov = _config_overrides_for_all(saved)
            ov[id(selected_ckpt_dropdown)] = {"choices": ckpt_names, "value": chosen_name}
            mode = "training" if still_running else "idle"
            return (
                _format_training_status_badge(snap.status, snap.pid, snap.returncode),
                snap.log_text,
                snap.eta_summary,
                gr.Timer(active=still_running),
                _project_paths_summary(proj),
                rows,
                msg,
                ckpts,
                chosen_full,
                exp_prev,
                *_ui_lock_updates(mode, ov),
            )

        def _on_refresh_env():
            yield "🔄 環境ステータスを確認中...", *_ui_lock_updates("busy")
            md = initial_env_md
            try:
                md = format_environment_status_md(inspect_environment())
            except Exception as exc:
                md = f"⚠️ 環境ステータス確認エラー: {exc}"
                console_log(f"[EnvCheck][ERROR] {exc}")
            finally:
                next_mode = "training" if TRAINING_MANAGER.is_running() else "idle"
            yield md, *_ui_lock_updates(next_mode)

        def _on_load_project(proj: str, export_pat: str):
            yield (
                _project_paths_summary(proj),
                [],
                "🔄 プロジェクトを読込中...",
                None,
                "（読込中...）",
                None,
                "",
                [],
                "",
                "",
                *_ui_lock_updates("busy"),
            )
            ov: dict[int, dict[str, Any]] = {}
            exp_prev = ""
            try:
                _save_si_partial({"project_name": proj})
                rows, msg = load_dataset_state(proj)
                ckpts, ckpt_names, chosen_name, first_full = _resolve_ckpt_selection(proj, None)
                ov[id(selected_ckpt_dropdown)] = {"choices": ckpt_names, "value": chosen_name}
                exp_prev = preview_export_speaker_path(proj, chosen_name, export_pat)
                console_log(f"[Project] {msg}")
            except Exception as exc:
                rows = []
                msg = f"❌ プロジェクト読込エラー: {exc}"
                ckpts = []
                ov[id(selected_ckpt_dropdown)] = {"choices": [], "value": None}
                first_full = ""
                console_log(f"[Project][ERROR] {exc}")
            finally:
                next_mode = "training" if TRAINING_MANAGER.is_running() else "idle"
            yield (
                _project_paths_summary(proj),
                rows,
                msg,
                None,
                "（表の行をクリックしてください）",
                None,
                "",
                ckpts,
                first_full,
                exp_prev,
                *_ui_lock_updates(next_mode, ov),
            )

        def _on_reset_all():
            no_op = (gr.update(),) * (10 + len(ALL_CONTROLS))
            if TRAINING_MANAGER.is_running():
                gr.Warning("学習実行中は設定をリセットできません。完了または停止後に実行してください。")
                return no_op
            cfg = reset_si_config_section("all", preview_presets=PREVIEW_TEXT_PRESETS)
            saved = cfg["saved"]
            last_selected_preset[0] = str(saved["preview_preset"])
            proj = str(saved["project_name"])
            rows, msg = load_dataset_state(proj)
            ckpts, ckpt_names, chosen_name, chosen_full = _resolve_ckpt_selection(proj, None)
            exp_prev = preview_export_speaker_path(proj, chosen_name, str(saved["export_pattern"]))
            ov = _config_overrides_for_all(saved)
            ov[id(selected_ckpt_dropdown)] = {"choices": ckpt_names, "value": chosen_name}
            gr.Info("全設定を初期値に戻しました。")
            return (
                _project_paths_summary(proj),
                rows,
                msg,
                None,
                "（表の行をクリックしてください）",
                None,
                "",
                ckpts,
                chosen_full,
                exp_prev,
                *_ui_lock_updates("idle", ov),
            )

        def _on_upload_files(proj: str, files: object, current_rows: Any):
            paths = _coerce_uploaded_paths(files)
            if not paths:
                yield (
                    current_rows,
                    "有効なファイルが見つかりませんでした。",
                    None,
                    *_ui_lock_updates("training" if TRAINING_MANAGER.is_running() else "idle"),
                )
                return
            yield current_rows, "🔄 音声/動画ファイルを取り込み中（CMD コンソールでも状況を確認できます）...", None, *_ui_lock_updates("busy")
            updated = current_rows
            msg = ""
            try:
                _save_si_partial({"project_name": proj})
                updated, msg = ingest_media_files(proj, paths, current_rows)
            except Exception as exc:
                msg = f"❌ ファイル取込エラー: {exc}"
                console_log(f"[Step1][取込][ERROR] {exc}")
                gr.Warning(msg)
            finally:
                next_mode = "training" if TRAINING_MANAGER.is_running() else "idle"
            yield updated, msg, None, *_ui_lock_updates(next_mode)

        def _on_scan_folder(proj: str, folder: str, current_rows: Any):
            yield current_rows, "🔄 フォルダを読み込み中...", *_ui_lock_updates("busy")
            updated = current_rows
            msg = ""
            try:
                _save_si_partial({"project_name": proj, "folder_input": folder})
                paths = scan_folder_media(folder)
                if not paths:
                    msg = f"対象拡張子の音声・動画ファイルが見つかりませんでした: {folder}"
                    console_log(f"[Step1][フォルダ読込] {msg}")
                else:
                    updated, msg = ingest_media_files(proj, paths, current_rows)
            except Exception as exc:
                msg = f"⚠️ フォルダ読込エラー: {exc}"
                console_log(f"[Step1][フォルダ読込][ERROR] {exc}")
            finally:
                next_mode = "training" if TRAINING_MANAGER.is_running() else "idle"
            yield updated, msg, *_ui_lock_updates(next_mode)

        def _on_transcribe(proj: str, current_rows: Any, only_missing: bool, progress=gr.Progress()):
            yield (
                current_rows,
                "🎙️ 文字起こしを実行中です（CMD コンソールでも進捗・結果を確認できます）...",
                *_ui_lock_updates("busy"),
            )
            updated = current_rows
            msg = ""
            try:
                _save_si_partial({"project_name": proj})

                def _pcb(done: int, total: int, label: str) -> None:
                    if total > 0:
                        progress(float(done) / float(total), desc=f"文字起こし ({done}/{total}): {label}")

                updated, msg = transcribe_project_rows(
                    proj,
                    current_rows,
                    only_missing=only_missing,
                    progress_cb=_pcb,
                )
            except Exception as exc:
                msg = f"❌ 文字起こしエラー: {exc}"
                console_log(f"[Step1][文字起こし][ERROR] {exc}")
                gr.Warning(msg)
            finally:
                next_mode = "training" if TRAINING_MANAGER.is_running() else "idle"
            yield updated, msg, *_ui_lock_updates(next_mode)

        def _on_save_table(proj: str, current_rows: Any):
            rows = normalize_table_rows(current_rows)
            saved_path = save_dataset_state(proj, rows)
            msg = f"💾 編集内容を保存しました ({len(rows)} 件): {saved_path}"
            console_log(f"[Step1][保存] {msg}")
            return rows, msg

        def _on_clear_rows(proj: str):
            no_op = (gr.update(),) * 7
            if TRAINING_MANAGER.is_running():
                gr.Warning("学習実行中は作業データをクリアできません。完了または停止後に実行してください。")
                return no_op
            try:
                counts, msg = clear_project_working_data(proj)
            except Exception as exc:
                err_msg = f"❌ 作業データクリアエラー: {exc}"
                console_log(f"[Step1][完全クリア][ERROR] {exc}")
                gr.Warning(err_msg)
                return gr.update(), err_msg, gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
            if counts.get("failed_count", 0) > 0:
                gr.Warning("一部ファイルの削除に失敗しました。Step 1 実行ログを確認してください。")
            else:
                gr.Info("一覧リスト・コピー音声・Step 2 前処理データをクリアしました。")
            return (
                [],
                msg,
                None,
                "（未選択）",
                None,
                "",
                "ℹ️ Step 1 の作業データ（コピー音声・前処理データ）をクリアしました。音声を再投入後、改めて Step 2 を実行してください。",
            )

        def _on_select_row(proj: str, current_rows: Any, evt: gr.SelectData):
            rows = normalize_table_rows(current_rows)
            if evt is None or evt.index is None:
                return None, "（未選択）", None, ""
            row_idx = int(evt.index[0]) if isinstance(evt.index, (list, tuple)) else int(evt.index)
            if row_idx < 0 or row_idx >= len(rows):
                return None, "（範囲外）", None, ""
            row = rows[row_idx]
            filename = str(row[1])
            text = str(row[3])
            audio_path = get_project_dirs(proj)["working_audio_dir"] / filename
            play_path = str(audio_path) if audio_path.is_file() else None
            return row_idx, f"[{row_idx + 1}] {filename} ({row[4]})", play_path, text

        def _on_apply_quick_edit(proj: str, current_rows: Any, row_idx: int | None, edited_text: str):
            rows = normalize_table_rows(current_rows)
            if row_idx is None or row_idx < 0 or row_idx >= len(rows):
                return rows, "⚠️ 先に表から行をクリックして選択してください。"
            rows[row_idx][3] = str(edited_text)
            save_dataset_state(proj, rows)
            msg = f"↩️ 行 {row_idx + 1} ({rows[row_idx][1]}) のテキストを反映・保存しました。"
            console_log(f"[Step1][編集保存] {msg}")
            return rows, msg

        def _on_prepare(proj: str, current_rows: Any, norm_flag: bool, progress=gr.Progress()):
            yield (
                "⚙️ source.jsonl 生成 ＆ DACVAE Latent 前処理を実行中です（CMD コンソールでも進捗を確認できます）...",
                *_ui_lock_updates("busy"),
            )
            ok = False
            msg = ""
            try:
                _save_si_partial({"project_name": proj, "use_loudness_norm": bool(norm_flag)})

                def _pcb(ratio: float, desc: str) -> None:
                    progress(float(ratio), desc=desc)

                ok, msg = prepare_dataset_and_latents(
                    proj,
                    current_rows,
                    use_loudness_norm=bool(norm_flag),
                    progress_cb=_pcb,
                )
                if not ok:
                    gr.Warning("前処理に失敗または中止されました。ステータス欄と CMD を確認してください。")
                else:
                    gr.Info("source.jsonl ＆ DACVAE Latent の生成が完了しました。")
            except Exception as exc:
                ok = False
                msg = f"❌ 前処理中にエラーが発生しました: {exc}"
                console_log(f"[Step2][ERROR] {msg}")
                gr.Warning(msg)
            finally:
                next_mode = "training" if TRAINING_MANAGER.is_running() else "idle"
            yield msg, *_ui_lock_updates(next_mode)

        def _on_start_training(
            proj: str,
            base_src: str,
            cfg_path: str,
            steps: float,
            save_ev: float,
            bs: float,
            accum: float,
            workers: float,
            lr: float,
            tokens: float,
            prec: str,
            init_emb: str,
            seed: float,
        ):
            _save_si_partial(
                {
                    "project_name": proj,
                    "base_model_source": base_src,
                    "config_path": cfg_path,
                    "init_embed_path": init_emb,
                    "max_steps": int(steps),
                    "save_every": int(save_ev),
                    "learning_rate": float(lr),
                    "si_tokens": int(tokens),
                    "batch_size": int(bs),
                    "grad_accum": int(accum),
                    "num_workers": int(workers),
                    "train_precision": prec,
                    "train_seed": int(seed),
                }
            )
            try:
                snap = TRAINING_MANAGER.start(
                    project_name=proj,
                    base_model_source=base_src,
                    config_path_raw=cfg_path,
                    max_steps=int(steps),
                    save_every=int(save_ev),
                    batch_size=int(bs),
                    grad_accum=int(accum),
                    num_workers=int(workers),
                    learning_rate=float(lr),
                    si_tokens=int(tokens),
                    precision=prec,
                    init_embedding_path=init_emb,
                    seed=int(seed),
                )
                gr.Info("Speaker Inversion 学習プロセスを起動しました。")
                return (
                    _format_training_status_badge(snap.status, snap.pid, snap.returncode),
                    snap.log_text,
                    snap.eta_summary,
                    gr.Timer(active=True),
                    *_ui_lock_updates("training"),
                )
            except Exception as exc:
                console_log(f"[Step3][ERROR] 学習開始エラー: {exc}")
                gr.Warning(f"学習開始エラー: {exc}")
                return (
                    _format_training_status_badge("failed", None, -1),
                    f"⚠️ 学習を開始できませんでした: {exc}",
                    f"🔴 開始エラー: {exc}",
                    gr.Timer(active=False),
                    *_ui_lock_updates("idle"),
                )

        def _on_reset_step3():
            no_op = (gr.update(),) * 12
            if TRAINING_MANAGER.is_running():
                gr.Warning("学習実行中は設定をリセットできません。")
                return no_op
            cfg = reset_si_config_section("step3", preview_presets=PREVIEW_TEXT_PRESETS)
            s = cfg["saved"]
            bases = discover_local_base_checkpoints()
            base_val = str(s["base_model_source"])
            if base_val and base_val not in bases:
                bases = [base_val, *bases]
            gr.Info("Step 3（学習設定）を初期値に戻しました。")
            return (
                gr.Dropdown(choices=bases, value=base_val),
                str(s["config_path"]),
                str(s["init_embed_path"]),
                int(s["max_steps"]),
                int(s["save_every"]),
                float(s["learning_rate"]),
                int(s["si_tokens"]),
                int(s["batch_size"]),
                int(s["grad_accum"]),
                int(s["num_workers"]),
                str(s["train_precision"]),
                int(s["train_seed"]),
            )

        def _on_stop_training():
            snap = TRAINING_MANAGER.stop()
            still_running = snap.status == "running" and TRAINING_MANAGER.is_running()
            mode = "training" if still_running else "idle"
            return (
                _format_training_status_badge(snap.status, snap.pid, snap.returncode),
                snap.log_text,
                snap.eta_summary,
                gr.Timer(active=still_running),
                *_ui_lock_updates(mode),
            )

        def _on_poll_training(proj: str, current_ckpt: str | None, export_pat: str):
            snap = TRAINING_MANAGER.snapshot()
            still_running = snap.status == "running" and TRAINING_MANAGER.is_running()
            ckpts, ckpt_names, chosen_name, chosen_full = _resolve_ckpt_selection(proj, current_ckpt)
            exp_prev = preview_export_speaker_path(proj, chosen_name, export_pat)
            mode = "training" if still_running else "idle"
            return (
                _format_training_status_badge(snap.status, snap.pid, snap.returncode),
                snap.log_text,
                snap.eta_summary,
                gr.Timer(active=still_running),
                ckpts,
                chosen_full,
                exp_prev,
                *_ui_lock_updates(mode, {id(selected_ckpt_dropdown): {"choices": ckpt_names, "value": chosen_name}}),
            )

        def _on_refresh_ckpts(proj: str, current_ckpt: str | None, export_pat: str):
            return _preserve_ckpt_selection(proj, current_ckpt, export_pat)

        def _on_select_ckpt_row(proj: str, ckpts_val: Any, export_pat: str, evt: gr.SelectData):
            rows = ckpts_val.values.tolist() if hasattr(ckpts_val, "values") else (ckpts_val or [])
            if evt is None or evt.index is None:
                return gr.update(), "", gr.update()
            row_idx = int(evt.index[0]) if isinstance(evt.index, (list, tuple)) else int(evt.index)
            if row_idx < 0 or row_idx >= len(rows):
                return gr.update(), "", gr.update()
            filename = str(rows[row_idx][0])
            full_path = resolve_project_checkpoint_path(proj, filename)
            exp_prev = preview_export_speaker_path(proj, filename, export_pat)
            console_log(f"[Step4][選択] {filename} ({full_path})")
            return filename, full_path, exp_prev

        def _on_select_ckpt(proj: str, ckpt_name: str | None, export_pat: str):
            full_path = resolve_project_checkpoint_path(proj, ckpt_name) if ckpt_name else ""
            exp_prev = preview_export_speaker_path(proj, ckpt_name, export_pat)
            return full_path, exp_prev

        def _on_update_export_preview(proj: str, ckpt_name: str | None, export_pat: str):
            return preview_export_speaker_path(proj, ckpt_name, export_pat)

        def _on_apply_preset(current_text: str, evt: gr.SelectData):
            preset_name = str(evt.value if evt is not None else DEFAULT_PREVIEW_PRESET)
            last_selected_preset[0] = preset_name
            cfg = _load_current_si_cfg()
            preset_text, is_custom = resolve_preview_preset_text(preset_name, cfg.get("custom_preview_presets"))
            if not is_custom:
                return preset_text, gr.update(interactive=False)
            if preset_text.strip():
                return preset_text, gr.update(interactive=True)
            gr.Info(f"「{preset_name}」は未保存です。現在のテキストを「💾 選択中カスタム枠へ保存」で登録できます。")
            return gr.update(), gr.update(interactive=True)

        def _on_save_custom_preset(preset_name: str, text: str):
            if TRAINING_MANAGER.is_running():
                gr.Warning("学習実行中は保存できません。")
                return gr.update()
            chosen = str(preset_name or "").strip()
            last_selected_preset[0] = chosen
            if not is_custom_preview_preset(chosen):
                gr.Warning("標準の 4 つのプリセットは上書きできません。カスタム枠（カスタム 1〜5）を選択してください。")
                return gr.update(interactive=False)
            save_custom_preview_preset(chosen, text)
            if str(text or "").strip():
                gr.Info(f"「{chosen}」へ試聴テキストを保存しました。")
            else:
                gr.Info(f"「{chosen}」の内容をクリアしました。")
            return gr.update(interactive=True)

        def _on_preview_device_change(dev: str):
            choices = precisions_for_device(dev)
            return gr.Dropdown(choices=choices, value=choices[0])

        def _on_run_preview(
            proj: str,
            ckpt_name: str,
            base_src: str,
            preset_name: str,
            text: str,
            caption: str,
            dev: str,
            prec: str,
            steps: float,
            seed: str,
            progress=gr.Progress(),
        ):
            last_selected_preset[0] = str(preset_name or DEFAULT_PREVIEW_PRESET)
            yield None, "🔊 簡易試聴音声を生成中です（CMD コンソールでも進行を確認できます）...", *_ui_lock_updates("busy")
            wav_path = None
            log = ""
            try:
                _save_si_partial(
                    {
                        "project_name": proj,
                        "base_model_source": base_src,
                        "preview_preset": preset_name,
                        "preview_text": text,
                        "preview_caption": caption,
                        "preview_device": dev,
                        "preview_precision": prec,
                        "preview_steps": int(steps),
                        "preview_seed": str(seed),
                    }
                )
                progress(0.2, desc="モデル準備 ＆ 音声合成中...")
                wav_path, log = synthesize_preview(
                    project_name=proj,
                    speaker_embed_path=ckpt_name,
                    base_model_source=base_src,
                    text=text,
                    caption=caption,
                    model_device=dev,
                    model_precision=prec,
                    num_steps=int(steps),
                    seed_raw=seed,
                )
                progress(1.0, desc="試聴音声生成完了")
            except Exception as exc:
                log = f"⚠️ 簡易試聴エラー: {exc}"
                console_log(f"[Step4][試聴][ERROR] {exc}")
                gr.Warning(log)
            finally:
                next_mode = "training" if TRAINING_MANAGER.is_running() else "idle"
            yield wav_path, log, *_ui_lock_updates(next_mode)

        def _on_unload_preview():
            yield "🧹 試聴モデルを解放中...", *_ui_lock_updates("busy")
            msg = "🧹 試聴用モデルをメモリ・VRAMから解放しました。"
            try:
                clear_cached_runtime()
                console_log("[Step4][VRAM解放] 試聴用モデルをメモリ・VRAMから解放しました。")
            except Exception as exc:
                msg = f"⚠️ VRAM解放エラー: {exc}"
                console_log(f"[Step4][VRAM解放][ERROR] {exc}")
            finally:
                next_mode = "training" if TRAINING_MANAGER.is_running() else "idle"
            yield msg, *_ui_lock_updates(next_mode)

        def _on_export_checkpoint(proj: str, ckpt_name: str | None, export_pat: str):
            yield gr.update(), "💾 選択チェックポイントを固有名で保存中...", gr.update(), *_ui_lock_updates("busy")
            copy_val: Any = gr.update()
            status_msg = ""
            prev_val = preview_export_speaker_path(proj, ckpt_name, export_pat)
            try:
                _save_si_partial({"project_name": proj, "export_pattern": export_pat})
                exported_path, status_msg = export_named_speaker_checkpoint(proj, ckpt_name, export_pat)
                copy_val = exported_path
                gr.Info("選択チェックポイントを固有名で保存しました。")
            except Exception as exc:
                status_msg = f"❌ 固有名保存エラー: {exc}"
                console_log(f"[Step4][固有名保存][ERROR] {exc}")
                gr.Warning(status_msg)
            finally:
                next_mode = "training" if TRAINING_MANAGER.is_running() else "idle"
            yield copy_val, status_msg, prev_val, *_ui_lock_updates(next_mode)

        def _on_reset_step4(proj: str, ckpt_name: str | None):
            no_op = (gr.update(),) * 10
            if TRAINING_MANAGER.is_running():
                gr.Warning("学習実行中は設定をリセットできません。")
                return no_op
            cfg = reset_si_config_section("step4", preview_presets=PREVIEW_TEXT_PRESETS)
            s = cfg["saved"]
            last_selected_preset[0] = str(s["preview_preset"])
            p_dev = str(s["preview_device"])
            p_precs = precisions_for_device(p_dev)
            exp_prev = preview_export_speaker_path(proj, ckpt_name, str(s["export_pattern"]))
            gr.Info("Step 4（試聴・保存設定）を初期値に戻しました。")
            return (
                last_selected_preset[0],
                str(s["preview_text"]),
                str(s["preview_caption"]),
                p_dev,
                gr.Dropdown(choices=p_precs, value=str(s["preview_precision"])),
                int(s["preview_steps"]),
                str(s["preview_seed"]),
                str(s["export_pattern"]),
                exp_prev,
                gr.update(interactive=is_custom_preview_preset(last_selected_preset[0])),
            )

        # Wire events
        demo.load(
            _on_page_load,
            inputs=[selected_ckpt_dropdown],
            outputs=[
                train_status_md,
                train_log_box,
                train_eta_box,
                train_timer,
                project_paths_md,
                dataset_table,
                step1_status,
                ckpt_table,
                copy_path_box,
                export_preview_box,
                *ALL_CONTROLS,
            ],
            concurrency_limit=None,
        )
        refresh_env_btn.click(_on_refresh_env, outputs=[env_status_md, *ALL_CONTROLS])
        reload_project_btn.click(
            _on_load_project,
            inputs=[project_name, export_pattern_box],
            outputs=[
                project_paths_md,
                dataset_table,
                step1_status,
                selected_row_state,
                selected_file_label,
                preview_audio_input,
                quick_edit_text,
                ckpt_table,
                copy_path_box,
                export_preview_box,
                *ALL_CONTROLS,
            ],
        )
        reset_all_btn.click(
            fn=None,
            js=_make_exec_confirm_js("すべての設定（話者名・前処理・学習パラメータ・試聴・保存設定）を初期値に戻しますか？", "si_exec_reset_all"),
        )
        exec_reset_all_btn.click(
            _on_reset_all,
            outputs=[
                project_paths_md,
                dataset_table,
                step1_status,
                selected_row_state,
                selected_file_label,
                preview_audio_input,
                quick_edit_text,
                ckpt_table,
                copy_path_box,
                export_preview_box,
                *ALL_CONTROLS,
            ],
        )
        browse_folder_btn.click(_select_folder_dialog, inputs=[folder_input], outputs=[folder_input])
        upload_files.change(
            _on_upload_files,
            inputs=[project_name, upload_files, dataset_table],
            outputs=[dataset_table, step1_status, upload_files, *ALL_CONTROLS],
        )
        scan_folder_btn.click(
            _on_scan_folder,
            inputs=[project_name, folder_input, dataset_table],
            outputs=[dataset_table, step1_status, *ALL_CONTROLS],
        )

        def _on_transcribe_missing(proj: str, current_rows: Any, progress=gr.Progress()):
            yield from _on_transcribe(proj, current_rows, True, progress=progress)

        def _on_transcribe_all(proj: str, current_rows: Any, progress=gr.Progress()):
            yield from _on_transcribe(proj, current_rows, False, progress=progress)

        transcribe_missing_btn.click(
            _on_transcribe_missing,
            inputs=[project_name, dataset_table],
            outputs=[dataset_table, step1_status, *ALL_CONTROLS],
        )
        transcribe_all_btn.click(
            _on_transcribe_all,
            inputs=[project_name, dataset_table],
            outputs=[dataset_table, step1_status, *ALL_CONTROLS],
        )
        save_table_btn.click(_on_save_table, inputs=[project_name, dataset_table], outputs=[dataset_table, step1_status])
        clear_rows_btn.click(
            fn=None,
            js=_make_exec_confirm_js(
                "一覧リストに加え、このプロジェクト内へコピー済みの音声ファイル（audio/）および Step 2 前処理データ（source.jsonl / latents / manifest）をすべて削除します。\n"
                "※元のフォルダにある原本ファイルと学習済みモデル（outputs/）は削除されません。\n"
                "実行してよろしいですか？",
                "si_exec_clear_rows",
            ),
        )
        exec_clear_rows_btn.click(
            _on_clear_rows,
            inputs=[project_name],
            outputs=[
                dataset_table,
                step1_status,
                selected_row_state,
                selected_file_label,
                preview_audio_input,
                quick_edit_text,
                step2_status,
            ],
        )
        dataset_table.select(
            _on_select_row,
            inputs=[project_name, dataset_table],
            outputs=[selected_row_state, selected_file_label, preview_audio_input, quick_edit_text],
        )
        apply_quick_edit_btn.click(
            _on_apply_quick_edit,
            inputs=[project_name, dataset_table, selected_row_state, quick_edit_text],
            outputs=[dataset_table, step1_status],
        )
        prepare_btn.click(
            _on_prepare,
            inputs=[project_name, dataset_table, use_loudness_norm],
            outputs=[step2_status, *ALL_CONTROLS],
        )
        start_train_btn.click(
            _on_start_training,
            inputs=[
                project_name,
                base_model_source,
                config_path_box,
                max_steps_num,
                save_every_num,
                batch_size_num,
                grad_accum_num,
                num_workers_num,
                learning_rate_num,
                si_tokens_num,
                train_precision,
                init_embed_box,
                train_seed_num,
            ],
            outputs=[train_status_md, train_log_box, train_eta_box, train_timer, *ALL_CONTROLS],
        )
        reset_step3_btn.click(
            fn=None,
            js=_make_exec_confirm_js("Step 3（学習設定）を初期値に戻しますか？", "si_exec_reset_step3"),
        )
        exec_reset_step3_btn.click(
            _on_reset_step3,
            outputs=[
                base_model_source,
                config_path_box,
                init_embed_box,
                max_steps_num,
                save_every_num,
                learning_rate_num,
                si_tokens_num,
                batch_size_num,
                grad_accum_num,
                num_workers_num,
                train_precision,
                train_seed_num,
            ],
        )
        stop_train_btn.click(
            _on_stop_training,
            outputs=[train_status_md, train_log_box, train_eta_box, train_timer, *ALL_CONTROLS],
            concurrency_limit=None,
        )
        refresh_train_btn.click(
            _on_poll_training,
            inputs=[project_name, selected_ckpt_dropdown, export_pattern_box],
            outputs=[
                train_status_md,
                train_log_box,
                train_eta_box,
                train_timer,
                ckpt_table,
                copy_path_box,
                export_preview_box,
                *ALL_CONTROLS,
            ],
            concurrency_limit=None,
        )
        train_timer.tick(
            _on_poll_training,
            inputs=[project_name, selected_ckpt_dropdown, export_pattern_box],
            outputs=[
                train_status_md,
                train_log_box,
                train_eta_box,
                train_timer,
                ckpt_table,
                copy_path_box,
                export_preview_box,
                *ALL_CONTROLS,
            ],
            concurrency_limit=None,
        )
        refresh_ckpt_btn.click(
            _on_refresh_ckpts,
            inputs=[project_name, selected_ckpt_dropdown, export_pattern_box],
            outputs=[ckpt_table, selected_ckpt_dropdown, copy_path_box, export_preview_box],
        )
        ckpt_table.select(
            _on_select_ckpt_row,
            inputs=[project_name, ckpt_table, export_pattern_box],
            outputs=[selected_ckpt_dropdown, copy_path_box, export_preview_box],
        )
        selected_ckpt_dropdown.change(
            _on_select_ckpt,
            inputs=[project_name, selected_ckpt_dropdown, export_pattern_box],
            outputs=[copy_path_box, export_preview_box],
        )
        export_pattern_box.input(
            _on_update_export_preview,
            inputs=[project_name, selected_ckpt_dropdown, export_pattern_box],
            outputs=[export_preview_box],
        )
        project_name.input(
            _on_update_export_preview,
            inputs=[project_name, selected_ckpt_dropdown, export_pattern_box],
            outputs=[export_preview_box],
        )
        preview_preset_dropdown.select(
            _on_apply_preset,
            inputs=[preview_text_box],
            outputs=[preview_text_box, save_custom_preset_btn],
        )
        save_custom_preset_btn.click(
            _on_save_custom_preset,
            inputs=[preview_preset_dropdown, preview_text_box],
            outputs=[save_custom_preset_btn],
        )
        preview_device.select(_on_preview_device_change, inputs=[preview_device], outputs=[preview_precision])
        run_preview_btn.click(
            _on_run_preview,
            inputs=[
                project_name,
                selected_ckpt_dropdown,
                base_model_source,
                preview_preset_dropdown,
                preview_text_box,
                preview_caption_box,
                preview_device,
                preview_precision,
                preview_steps,
                preview_seed,
            ],
            outputs=[preview_out_audio, preview_status_box, *ALL_CONTROLS],
        )
        unload_preview_btn.click(_on_unload_preview, outputs=[preview_status_box, *ALL_CONTROLS])
        export_ckpt_btn.click(
            _on_export_checkpoint,
            inputs=[project_name, selected_ckpt_dropdown, export_pattern_box],
            outputs=[copy_path_box, export_status_box, export_preview_box, *ALL_CONTROLS],
        )
        reset_step4_btn.click(
            fn=None,
            js=_make_exec_confirm_js("Step 4（試聴・固有名エクスポート設定）を初期値に戻しますか？", "si_exec_reset_step4"),
        )
        exec_reset_step4_btn.click(
            _on_reset_step4,
            inputs=[project_name, selected_ckpt_dropdown],
            outputs=[
                preview_preset_dropdown,
                preview_text_box,
                preview_caption_box,
                preview_device,
                preview_precision,
                preview_steps,
                preview_seed,
                export_pattern_box,
                export_preview_box,
                save_custom_preset_btn,
            ],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Irodori-TTS Speaker Inversion Studio WebUI")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7861)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    theme_css = load_theme_css() + "\n" + EXTRA_SI_CSS
    demo = build_ui()
    demo.queue(default_concurrency_limit=1)
    demo.launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=bool(args.share),
        debug=bool(args.debug),
        inbrowser=not bool(args.no_browser),
        css=theme_css,
        allowed_paths=get_allowed_paths(),
    )


if __name__ == "__main__":
    main()
