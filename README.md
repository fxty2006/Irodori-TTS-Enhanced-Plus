---
license: mit
language:
  - ja
pipeline_tag: text-to-speech
base_model:
  - Aratako/Irodori-TTS-v4.1-Small
  - Aratako/Irodori-TTS-v4.1-Small-MF
  - Aratako/Irodori-TTS-v4-Large
tags:
  - tts
  - irodori-tts
  - japanese
  - voice-cloning
  - gradio
  - webui
---

# Irodori-TTS Enhanced Plus (v0.5.1-stable)

[![GitHub](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/fxty2006/Irodori-TTS-Enhanced-Plus)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Mirror-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/charanporan/Irodori-TTS-Enhanced-Plus)
[![Base Model](https://img.shields.io/badge/Base%20Model-Aratako%2FIrodori--TTS-yellow)](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)

> **📌 パッケージ種別のご案内**: 本リポジトリは、`Aratako/Irodori-TTS` シリーズ（モデル重みは初回起動時に公式リポジトリから自動取得）をローカルPC（NVIDIA RTX GPU環境等）で快適に運用するための **高機能拡張 WebUI パッケージ（ソースコード一式）** です。

本リポジトリは、[Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)（本家）の最新推論コア（**v4.1-Small, MeanFlow 4step, v4-Large**）を基盤に、有志の複数行対応スクリプト（第一世代エンハンス版）を経て、音質ノイズ対策・LLM感情絵文字アシスト・スレートUI刷新・独立型 Speaker Inversion 作成支援 WebUI 統合・モジュール分割リファクタリングを施した **Charanporan** による拡張開発プロジェクトです。

---

## 最短インストール手順（Windows / NVIDIA GPU）

> **検証済み環境**: Windows 64bit / NVIDIA RTX GPU（CUDA 12.8 対応ドライバ）/ **Python `3.12`（推奨）・Python `3.10`** / `uv`  
> **空き容量目安**: 1 モデル利用でも **15 GB 程度以上**、複数モデル（`v4-Large`・文字起こし等）を使う場合は **30 GB 以上推奨**（初回モデル取得・`.venv`・`uv` キャッシュ合計の目安）。  
> ※ 上記以外の環境（CPU / AMD / Intel GPU、macOS / Linux、`pip` 単独導入）は本リリースで未検証です。

### 前提ツール（未導入の場合のみ）
- **Git**（`dacvae`・`silentcipher` の取得に必須）
  ```powershell
  winget install --id=Git.Git -e
  ```
- **uv**（Python 本体に同梱されないため別途必要。`uv.lock` の再現に必須）
  ```powershell
  winget install --id=astral-sh.uv -e
  ```
- ※ Git / `uv` をインストールした**後は、PowerShell を一度閉じて開き直して**ください（PATH 反映のため）。
- **FFmpeg**（任意：話者登録・声質モデル作成ツールで `.mp3` / `.m4a` / `.mp4` 等を読み込む場合のみ）

### インストール手順

1. リポジトリを取得します（配置先は短い英数字パス推奨。例：`D:\Irodori-TTS-Enhanced-Plus`）。

```powershell
git clone https://github.com/fxty2006/Irodori-TTS-Enhanced-Plus.git
```

2. 取得したフォルダへ移動します。

```powershell
cd Irodori-TTS-Enhanced-Plus
```

3. 仮想環境を作成し、CUDA 12.8 版の依存パッケージを導入します（A・B のどちらか一方のみ実行）。

#### A. Python `3.12` で入れる場合（推奨・既定）

```powershell
uv sync --frozen --extra cu128
```

#### B. Python `3.10` で入れる場合

```powershell
uv sync --frozen --python 3.10 --extra cu128
```

4. 起動バッチをダブルクリックします。
   - **Irodori-TTS 本体（音声生成 WebUI / ポート `7860`）**: `run_irodori_enhanced_plus_webui.bat`
   - **話者登録・声質モデル作成ツール（Speaker Inversion Studio / ポート `7861`）**: `run_speaker_inversion_webui.bat`
   - モデルのキャッシュ（`hf_cache/`）と一時ファイル（`.tmp/`）はリポジトリ直下へ自動固定され、初回起動時にモデルが自動取得されます。

### アップデート手順
1. 起動中の WebUI の黒いウィンドウ（ポート `7860` / `7861`）をすべて閉じます。
2. フォルダ直下の **`update_irodori_enhanced_plus.bat`** をダブルクリックします。
   - `git pull --ff-only` で最新コードを取得し、`uv sync --frozen` で依存パッケージを同期します（既存 `.venv` が Python `3.10` の場合は `3.10` を維持します）。
   - `hf_cache/`・`models/`・`outputs/`・`data/`・設定 JSON は保持されます。追跡ファイルにローカル変更がある場合は安全のため自動停止します。
   - ※ `update_irodori_enhanced_plus.bat` がまだ入っていない旧版から更新する初回のみ、PowerShell でフォルダ移動後に `git pull --ff-only` を 1 回実行してください。

<details>
<summary>うまくいかないとき・別環境 / Cドライブ容量を抑えたい場合</summary>

- **`git` / `uv` が「認識されません」と出る**: インストール後に PowerShell を閉じずに続けて実行している可能性があります。PowerShell を開き直してください。
- **`winget` が使えない環境**:
  - Git 公式: https://git-scm.com/downloads/win
  - `uv` 公式: https://docs.astral.sh/uv/getting-started/installation/
- **Cドライブの容量を使いたくない場合**:
  - 既定では `uv` のキャッシュと取得した Python 本体が Cドライブ（ユーザープロファイル配下）に保存されます。別ドライブに置きたい場合は、**`uv sync` を実行する前に**ユーザー環境変数 `UV_CACHE_DIR`（例：`D:\uv\cache`）と `UV_PYTHON_INSTALL_DIR`（例：`D:\uv\python`）を設定し、PowerShell を開き直してください。
  - なお、本アプリのモデルキャッシュ（`hf_cache/`）と一時ファイル（`.tmp/`）は追加設定なしでリポジトリ直下に固定されます。
- **NVIDIA 以外の環境（CPU / AMD / Intel GPU）や macOS / Linux**:
  - 本手順の `--extra cu128` と `.bat` は Windows 64bit + NVIDIA GPU 専用です。`pyproject.toml` には `cpu` / `rocm` / `xpu` 定義もありますが、本リリースでは未検証です。
- **Python 標準の `pip` について**:
  - `pip` 単独導入は `uv.lock` の再現性が効かず、本リリースでは未検証のため手順に含めていません。

</details>

---

## 3つの系譜と機能比較表 (3 Versions Comparison)

| 機能・仕様 | ① 本家 (Aratako/Irodori-TTS) | ② 第一世代エンハンス版 | ③ 当・魔改造版 (Irodori-TTS-Enhanced-Plus v0.5.1) |
|---|---|---|---|
| **作者 / 開発者** | Aratako 氏 | 有志コミュニティ非公式スクリプト | **Charanporan** |
| **スクリプト名** | `gradio_app.py` / `gradio_app_voicedesign.py` | `gradio_app_enhance.py` (初期) | **`gradio_app_enhance.py` (Enhanced Plus)** |
| **ブラウザタブ名** | `Irodori-TTS Gradio` | `Irodori-TTS Gradio` | **`【改造版】Irodori-TTS Enhanced Plus`** |
| **対象モデル** | v4.1-Small / MeanFlow / v4-Large | v3モデル中心 | **v4.1-Small / MeanFlow / v4-Large 対応** |
| **テキスト入力・掛け合い** | 1行単一テキスト | 複数行一括連続生成 (改行ループ) | **複数行一括連続生成 (最大50行)**<br>**2話者掛け合い＆行別リストUI（話者選択DD・個別Caption指定）** |
| **音声結合 (Merge)** | なし | あり (基本自動結合) | **あり (前後・行間無音秒数をミリ秒制御)** |
| **音質・ノイズ対策** | なし | なし | **語尾コサイン（S字）フェードアウト (ブツ切り防止)**<br>**振幅トリミング (閾値 & マージンms)** |
| **感情表現アシスト** | 手動絵文字入力 | Gemini 2.5 Flash のみ | **Gemini API (最新モデル自動取得) & Ollama (Local)**<br>**効果名付き感情絵文字パレットUI** |
| **Voice Design** | 単発Caption指定 | 非対応 | **行別動的感情切り替え (Line-by-Line Dynamic Emotion)** |
| **対応モデル / 生成ステップ** | 40step (通常) / 4step (MeanFlow) | 40step固定 (v3) | **通常モデル(40step) ＆ MeanFlow 4step(超高速 0.1秒台) 両対応** |
| **発話時間予測** | 自動 Duration 推定 ＋ Duration Scale (0.5〜1.5) | 手動秒数固定 (30秒固定) | **自動 Duration 推定 ＋ Duration Scale (0.5〜1.5倍) を複数行へ完全統合** |
| **話者埋め込み (Speaker Inversion)** | CLI / 公式UI単体 | 非対応 | **独立作成支援 WebUI（ポート `7861` / 文字起こし・前処理・学習ETA・比較試聴・`models/speakers/` 固有名保管）**<br>**本番推論 WebUI（ポート `7860`）直接指定 ＆ `%filename%` 自動命名対応** |
| **設定管理システム** | なし (起動毎リセット) | なし | **`defaults` / `saved` 2系統完全分離**<br>**各アコーディオン別の一括初期化リセット (確認付き)**<br>**全アコーディオン開閉状態の自動復元** |
| **コード構造** | モノリシック構成 | モノリシック構成 | **完全独立モジュール分割構成 (ブロック化)** |
| **フォルダ選択** | パス手動入力 | パス手動入力 | **Windows GUI フォルダ選択ダイアログ** |
| **UIデザイン** | Gradio標準テーマ | Gradio標準テーマ | **カード型枠組み・スレートヘッダー帯**<br>**ダークモード / ライトモード完全両対応** |

---

## モジュール構造設計 (Architecture)

保守性・拡張性を最大化するため、巨大化したスクリプトを機能ごとに独立したモジュールへ完全分割しています。

- **`runtime_env.py`**: キャッシュ・一時フォルダ（`HF_HOME` / `HF_DATASETS_CACHE` / `TORCH_HOME` / `TEMP` / `TMP` / `GRADIO_TEMP_DIR`）のリポジトリ相対固定と、Gradio `allowed_paths` 動的生成の共通モジュール
- **`update_irodori_enhanced_plus.bat`**: 既存データ・設定および Python `3.10` / `3.12` 環境を保持したまま `git pull --ff-only` と `uv sync --frozen` を行う安全更新バッチ

- **`gradio_app_enhance.py`**: WebUI メインオーケストレーター（UI構築・推論パイプライン統括）
- **`config_manager.py`**: 出荷時初期値（`defaults`）と作業値（`saved`）を完全分離した2系統設定JSON管理
- **`audio_processor.py`**: 無音パディング・無音マージ・語尾コサイン（S字）フェードアウト・振幅トリミング・秒数計算
- **`llm_client.py`**: Gemini API（最新モデル動的ソート取得）およびローカル Ollama 通信・絵文字処理
- **`ui_components.py`**: 感情絵文字パレットおよびUIヘルパー部品
- **`webui_theme.css`**: スレート系デザイン、ダーク/ライトモード両対応の外部スタイルシート

### 話者埋め込み（Speaker Inversion）作成支援 WebUI（独立起動・ポート `7861`）

開発背景（なぜ専用 GUI を分離したか）・公式 CLI との比較表・詳しい使い方や推奨設定は [README_speaker_inversion.md](README_speaker_inversion.md) を参照してください。

- **`run_speaker_inversion_webui.bat`**: 独立 WebUI ランチャー（ポート `7861` / `hf_cache`・`.tmp` 相対固定）
- **`gradio_app_speaker_inversion.py`**: 音声配置・文字起こし編集・Latent 前処理・`train.py` 学習（250 step 区間 ETA 予測・全操作ロック・確認付きリセット）・比較試聴（標準 4 種保護＋カスタムプリセット 5 枠保存）・`models/speakers/` 固有名エクスポートの 4 ステップ WebUI
- **`speaker_inversion_pipeline.py`**: `.wav / .flac / .ogg` の FFmpeg なし直接読込、`.mp3 / .m4a / .mp4` 等各種音声・動画形式の `ffmpeg` 自動 WAV 変換、`DACVAECodec` 前処理・一時ワーカーサブプロセス管理、`train.py` プロセスツリー管理、`speaker_inversion_config.json` 設定＆カスタム枠管理、検証付きエクスポート
- **`speaker_inversion_worker.py`**: Step 1（文字起こし）および Step 2（DACVAE Latent 化）を一時サブプロセスで実行し、完了と同時にプロセス終了によって VRAM・システムメモリを完全解放する独立 GPU ワーカー
- **`speaker_inversion_transcriber.py`**: `litagin/anime-whisper` 直接推論（掛け声・息遣い対応、30 秒分割処理、推論後 VRAM 自動解放、CMD 進捗ログ）
  - ※ `configs/train_v4_small_speaker_inversion.yaml` を用いるため **`v4.1-Small` / `v4-Small`（RF 学習モデル）専用** です（`v4-Large` 非互換）。

---

## 改変・更新履歴 (Changelog & Release History)

### `v0.5.1.1-stable` 追補 (2026-12-28) - 安全アップデートバッチ追加
- **[New Tool] `update_irodori_enhanced_plus.bat` を追加**:
  - WebUI 終了案内、`git` / `uv` 存在チェック、追跡ファイルのローカル変更ガード、`git pull --ff-only`、既存 `.venv\pyvenv.cfg` の Python `3.10` 自動検知・維持を伴う `uv sync --frozen` を 1 本化（`hf_cache/`・`models/`・`outputs/`・`data/`・設定 JSON は非破壊保持）。

### `v0.5.1.1-stable` (2026-12-28) - ワンボタン絵文字削除＆不可視残骸除去修正
- **[New Feature] `🧹 絵文字を削除` ボタン追加（`gradio_app_enhance.py`）**:
  - `✨ Add Emojis` の隣に一括 `Text` 欄の絵文字をワンボタン削除するボタンと通知を追加。
- **[Fix] `remove_emojis()` の取り残し・不可視残骸バグ修正（`llm_client.py`）**:
  - 補足面絵文字に加えて `⏸️` / `⏩`（`\u23e9-\u23fa`）・不可視文字（`U+200D` / `U+FE0F` / `U+FE0E` / `U+20E3`）・`1️⃣` 等のキーキャップ・代表 BMP 絵文字（`✨` / `❤️` / `⚠️` 等）を除去しつつ、`♪♫★☆♡♥`・句読点・日本語・改行を保護。

### `v0.5.1-stable` (2026-12-28) - Python 3.10/3.12 両対応・環境変数共通化・配布安定化リリース
- **[Fix] Python `3.10` / `3.12` 両対応（`sentencepiece` 制約緩和）**:
  - `pyproject.toml` / `requirements.txt` の `sentencepiece>=0.1.99,<0.2` を `sentencepiece>=0.1.99` へ緩和し、`uv.lock` を `sentencepiece 0.2.3`（`cp310`〜`cp315` Windows ホイール対応）へ更新（他パッケージのバージョン変更なし）。
  - Python `3.10.22` および `3.12.16` の双方で、導入・トークナイズ・両 WebUI 起動 HTTP `200`・`v4.1-Small` 1 行オフライン推論（出力波形・振幅完全一致）を実測確認。
- **[Improvement] 環境変数・一時フォルダ固定の共通化（`runtime_env.py` 新設）と `TEMP`/`TMP` 上書き漏れ修正**:
  - `gradio_app_enhance.py`・`speaker_inversion_pipeline.py`・`speaker_inversion_worker.py` の環境変数固定を `runtime_env.py` へ統合し、`gradio_app_enhance.py` でも `import gradio` 前にリポジトリ相対固定を実行。
  - Windows 既定の `TEMP` / `TMP`（システムドライブ配下）が `os.environ.setdefault()` でスキップされていた潜在バグを修正し、`.bat` 以外からの直接起動時も `REPO_ROOT/.tmp` へ固定されるよう改善（別ドライブの明示指定は尊重）。
- **[Security / Portability] Gradio `allowed_paths` のドライブ全体ハードコード廃止**:
  - `gradio_app_enhance.py` の `allowed_paths=["D:/"]` および `speaker_inversion_pipeline.py` の `REPO_ROOT.anchor`（ドライブ全体許可）を廃止し、`REPO_ROOT`（配下の `data/`・`outputs/`・`models/`・`.tmp/`）＋起動時 `output_dir`（`%date%` 等プレースホルダ手前の親を解決）に限定。起動後に許可範囲外フォルダへ出力した場合は画面上に再起動案内の警告トーストを表示。
- **[Fix / Reliability] `config_manager.py` のパス固定とアトミック保存**:
  - `CONFIG_PATH` をカレントディレクトリ依存の相対パスから `Path(__file__).resolve().parent / "irodori_config.json"` へ変更し、`save_config()` を一時ファイル＋`fsync`＋`os.replace()` による破損防止書き込みへ改修。
- **[Improvement] 起動バッチ堅牢化・案内文言・README 整備**:
  - `run_irodori_enhanced_plus_webui.bat` / `run_irodori_official_v4_webui.bat` に環境変数固定・事前 `mkdir`・`.venv` 不在エラー案内・`PYTHONUNBUFFERED=1`・終了コード表示を追加。
  - `gradio_app_enhance.py` の `soundfile` 不在警告文を `uv sync --frozen --extra cu128` 確認案内へ適正化。
  - 本 `README.md` に最短インストール手順を追記。
- **※未検証範囲**: Speaker Inversion Studio での文字起こし（`anime-whisper`）・`DACVAE` 前処理・`train.py` 学習 E2E、および FFmpeg 9.1 での音声/動画変換実挙動は本リリース検証では未実施（起動 HTTP `200`・import・サブプロセス `--help` は確認済み）。

### `v0.5.0-stable` (2026-11-25) - 2話者掛け合い＆最大50行・行別話者/Caption管理リリース
- **[New Feature] 2話者掛け合い機能（話者1 / 話者2 独立2スロット化）**:
  - `🧬 Speaker Embedding (.speaker.safetensors)` および `🎙️ Reference Audio` の双方に「話者1 / 話者2」の独立2スロットを追加（タブ別排他・後方互換）。
  - `Speaker Embedding` タブには `models/speakers/` 配下を自動スキャンして選べるドロップダウン（＋再読込ボタン）を搭載し、Speaker Inversion Studio（ポート `7861`）で作成した話者ファイルを即座に選択可能に。
  - **【推奨・前提仕様】**: **2話者掛け合い機能は、声質の安定性および複数行連続推論時の再エンコード負荷回避のため、`.speaker.safetensors`（Speaker Embedding）の使用を想定・推奨しています。** `Reference Audio`（WAVファイル）でも2話者掛け合いは動作しますが、現行仕様では推論1行ごとに参照音声のエンコード処理が走るため生成時間が長くなります。
- **[New Feature] 一括テキスト統合・行別リスト展開UI（最大50行対応）**:
  - 一括 `Text` 欄の最大行数を 20 行 → **50 行** へ拡張。
  - 直下の「💬 行別 話者・個別Caption 設定」アコーディオンで `📋 行別リストへ反映` を押すことで、入力された行数分だけ「話者選択ドロップダウン（`話者1` / `話者2` / `参照なし`）・読み取り専用テキスト・個別 Caption 入力欄」を展開（`🔄 自動交互割当 (1⇔2)`・`1️⃣ 全行を話者1に統一` ボタン付き）。
  - テキスト編集は一括 `Text` 欄に一本化して状態不整合を防止し、未反映編集がある状態で生成した場合は警告通知を表示。
- **[Improvement] テキスト順（出力順）とファイル名順ソートが一致するファイル命名規則**:
  - 複数ファイル出力時、連番（`001`〜`050` / `B01-L01`〜`B03-L50`）を話者名より前方に配置（`irodori_{共通パターン}_{連番}_{話者名}.wav`）することで、エクスプローラー等のファイル名順ソートとセリフ順が常に一致するよう改善。マージファイルは複数話者使用時に `..._MERGED_B01_{話者1}_x_{話者2}.wav` 形式で出力。

### `v0.4.1-stable` (2026-11-20) - Speaker Inversion Studio メモリ完全解放・試聴カスタムプリセット・作業データ完全クリアリリース
- **[Improvement] Step 1 / Step 2 のサブプロセス分離による VRAM・システムメモリ完全解放（`speaker_inversion_worker.py`）**:
  - Step 1（`litagin/anime-whisper` 文字起こし）および Step 2（`DACVAECodec` Latent エンコード）を専用の一時サブプロセスで実行し、完了と同時に子プロセスを終了させて OS レベルで VRAM・RAM を完全解放するよう改修（親プロセスの CUDA コンテキスト未確保・メモリ残存防止）。
  - インプロセス経路における `latent_btd` テンソル参照残存を解消し、`AnimeWhisperTranscriber.unload()` に `.to("cpu")`・`torch.cuda.ipc_collect()` を追加。
- **[New Feature] Step 4 試聴テキストプリセットのカスタム 5 枠保存（標準 4 種保護）**:
  - 既存の標準 4 プリセットを上書き不可のまま保護しつつ、ユーザー入力を永続保存・呼び出しできるカスタム 5 枠（`カスタム 1（自由保存）`〜`カスタム 5（自由保存）`）と「💾 選択中カスタム枠へ保存」ボタンを追加。
  - 保存先を `speaker_inversion_config.json["custom_preview_presets"]` に分離し、Step 4 リセット・全体リセット実行時も登録済みカスタム枠が消えないよう保持（旧 JSON 読込時の後方互換自動補完対応）。
- **[Improvement] Step 1「🗑️ 一覧＆作業データをクリア」の完全クリア化（確認ダイアログ付き）**:
  - 確認ダイアログ承認後に、テーブル一覧に加えてプロジェクト内コピー音声（`audio/`）および Step 2 前処理データ（`source.jsonl`・`latents/*.pt`・`target_speaker_manifest.jsonl`・`*.irodori_index.pt`）を一括削除するよう強化（再投入時の `_1.wav` 重複や Step 2 押し忘れによる旧マニフェスト誤学習を防止）。
  - 学習実行中ガードおよび `data/speaker_inversion/<プロジェクト名>/` 配下限定のパス境界検証を備え、元フォルダ上の原本ファイルおよび `outputs/` の学習済み成果物は削除対象外として保護。

### `v0.4.0-stable` (2026-11-17) - Speaker Inversion Studio（話者埋め込み作成専用 WebUI）追加リリース
- **[New Feature] 独立型 Speaker Inversion 作成支援 WebUI の新設（ポート `7861`）**:
  - 本番推論 WebUI（ポート `7860`）の設定・VRAM と競合せず、話者埋め込み（`*.speaker.safetensors`）の作成・比較・保管までを 4 ステップで完結できる **Irodori-TTS Speaker Inversion Studio** を追加（[run_speaker_inversion_webui.bat](run_speaker_inversion_webui.bat) / [README_speaker_inversion.md](README_speaker_inversion.md)）。
  - **FFmpeg 2 段対応オーディオ/動画取込**: `.wav / .flac / .ogg` は `soundfile` で FFmpeg なし直読、`.mp3 / .m4a / .mp4` 等は自動検出した `ffmpeg` でモノラル PCM WAV へ展開し、Windows 環境での `torchcodec` 依存エラーを回避。
  - **`litagin/anime-whisper` 文字起こし ＆ 編集ワークフロー**: 掛け声・息遣いを保持した自動文字起こし、行クリック試聴・テキスト微修正・`normalize_text()` 空文字事前ガードおよび推論後の自動 VRAM 解放を実装。
  - **`train.py` 安全実行・250 step 区間 ETA 監視・操作ロック**: CMD リアルタイム進捗ログ出力、250 step 区間基準の残り推定時間表示、実行中の排他ロック、プロセスツリー安全停止（`taskkill`）を搭載。
  - **設定 2 系統自動保存 ＆ リセット（`speaker_inversion_config.json`）**: 推論側と同様に `defaults` / `saved` 2 系統 JSON で前回実行設定を自動復元（`.gitignore` 追加済み）し、非対応環境や欠損ファイル時は安全な既定値へフォールバック。全体 / Step 3 / Step 4 の確認ダイアログ付き初期値復元ボタンを追加。
  - **中間世代比較試聴 ＆ 固有名エクスポート（`models/speakers/`）**: 少サンプル学習終盤の過学習（早口化）を見抜いて途中ステップ（例: `checkpoint_0001000`）を採用できるよう、同一 Seed・抑揚比較プリセット試聴と、親学習スクリプト（`train.py`）無改造での `%date%/%話者名%_%step%` 変数対応・検証付きコピー保存機能を実装。
- **[Docs] 開発背景・CLI 比較表・実践ガイド整備**:
  - [README_speaker_inversion.md](README_speaker_inversion.md) に専用 GUI 開発背景、公式 CLI との比較表、VRAM 別（24GB / 16GB / 8GB）パラメータ目安、Step 0〜4 実践ガイド、既知の制約・エラー仕様を体系的に整備。

### `v0.3.1-stable` (2026-11-14) - 音声フェードアウト不具合修正・音質改善リリース
- **[Bugfix] 語尾フェードアウト（`tail_fade_enabled` / `tail_margin_seconds`）が有効にならない不具合を修正**:
  - `gradio_app_enhance.py` から `SamplingRequest` へ設定値が伝搬されておらず、かつ未指定時のデフォルト値 `tail_margin_frames=10` により UI が OFF でも推論ランタイム側で暗黙のフェードがかかっていた問題を解消（`tail_margin_frames=0` を明示指定し、後処理パイプライン側での一元制御へ統一）。
  - 推論直後に実行される `_trim_silence` がフェード減衰部分を無音閾値以下と判定して切り捨てていた問題を解消するため、処理順序を **「① `_trim_silence`（無音トリミング） → ② `_apply_tail_fade`（語尾フェードアウト） → ③ `_pad_silence` / `_merge_audio_candidates`（前後・行間無音付与）」** へ適正化。個別WAVおよび全行マージWAVの双方に指定通りの余韻が反映されるよう修正。
- **[Improvement] コサイン（S字）フェードアウトカーブの採用（`audio_processor.py`）**:
  - `apply_tail_fade` 関数を新設し、直線減衰より聴覚上自然なコサイン（S字）減衰窓 `0.5 * (1.0 + torch.cos(t))`（`t` ∈ `[0, π]`）を採用。指定秒数が発話時間より長い場合の安全クランプにも対応。
  - UI（`tail_fade_enabled` チェックボックス説明文）をコサイン（S字）フェードアウト仕様に合わせて更新。
- **[Fix] `trim_silence` の尾部トリム境界フェードアウト実装（`audio_processor.py`）**:
  - 先頭境界（`front_fade_len`）のみに留まっていた微小フェード処理を尾部マージン境界（`back_fade_len`）にも実装し、トリム境界のクリックノイズを防止。

### `v0.3.0-stable` (2026-10) - 機能拡張＆モジュール分割リファクタリング版 初回安定リリース
- 本家 `Aratako/Irodori-TTS` 最新コア（`v4.1-Small`, `MeanFlow 4step`, `v4-Large`）統合、複数行連続生成・行別 Voice Design キャプション・感情絵文字パレット・Gemini/Ollama アシスト・2系統設定 JSON 管理（`defaults` / `saved`）・モジュール6分割・スレート UI 導入。

---

## 本家 (Aratako/Irodori-TTS) のコア技術とアーキテクチャ

本家リポジトリ（コミット `89f9d8f`）の最新アーキテクチャをそのまま継承しています。

- **Flow Matching TTS**: DACVAE 連続潜在空間上の Rectified Flow Diffusion Transformer (RF-DiT)
- **MeanFlow 蒸留モデル (MF)**: 通常30〜40ステップ必要な推論を、わずか **4ステップ** で高品質出力可能
- **Multi-modal Voice Design**: テキスト、参照音声（最大120秒）、声質キャプションによる 3-branch conditioning
- **Automatic Duration Prediction**: テキスト長からモデルが最適秒数を自動算出（`FIXED_SECONDS` の廃止）
- **Speaker Inversion**: 学習済み話者埋め込みトークン（`*.speaker.safetensors`）の読み込み対応
- **電子透かし (SilentCipher)**: 生成音声への知覚困難な電子透かしの自動埋め込み

---

## 利用規約と倫理規定 (Ethics & License)

- **ライセンス**: **MIT License** (`Copyright (c) 2026 Aratako` / `Copyright (c) 2026 Charanporan`)
- **倫理制限 (本家モデルカード準拠)**:
  1. **無断での音声クローンの禁止**: 実在人物（声優・著名人等）の音声を本人の明示的同意なくクローンしないこと。
  2. **欺瞞コンテンツの禁止**: ディープフェイクや虚偽情報の拡散を目的とした音声生成を行わないこと。
  3. **参照音声の尊重**: 著作権・肖像権を侵害する音源を無断で使用しないこと。
  4. **なりすまし・悪用の禁止**。

---

## 謝辞 (Acknowledgments)

- **Aratako 氏**: 素晴らしい日本語音声合成モデル「Irodori-TTS」の開発およびオープンソース公開に深く感謝いたします。
- **第一世代エンハンス版 開発コミュニティの皆様**: 複数行テキスト生成と音声マージの原型となるスクリプトを公開された有志開発者の皆様に感謝いたします。
