# Irodori-TTS Enhanced Plus (fxty2006 拡張開発版 v0.1.0-enhance-plus)

本リポジトリは、[Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)（本家）および有志による複数行対応派生スクリプト（第一世代エンハンス版）をベースに、音質ノイズ対策・LLM感情絵文字アシスト・UIデザイン刷新を行った [fxty2006 (CharanPoran)](https://github.com/fxty2006) による拡張開発版 **`v0.1.0-enhance-plus`** です。

---

## 3つの系譜と機能比較表 (3 Versions Comparison)

| 機能・仕様 | ① 本家 (Aratako/Irodori-TTS) | ② 第一世代エンハンス版 | ③ 当・魔改造版 (fxty2006 Irodori-TTS-Enhanced-Plus) |
|---|---|---|---|
| **作者 / 開発者** | Aratako 氏 | 有志コミュニティ非公式スクリプト | **fxty2006 (CharanPoran)** |
| **スクリプト名** | `gradio_app.py` | `gradio_app_enhance.py` (初期) | `gradio_app_enhance.py` (最新改修版) |
| **対象モデル** | v3/v4-Small (単一/統合モデル) | v3モデル中心 | **v3 / v4-Small および互換モデル** |
| **テキスト入力** | 1行単一テキスト | 複数行一括連続生成 | 複数行一括連続生成 |
| **音声結合 (Merge)** | なし | あり (基本結合) | **あり (前後・行間無音秒数をミリ秒制御)** |
| **音質・ノイズ対策** | なし | なし | **語尾フェードアウト (ブツ切り防止)**<br>**振幅トリミング (閾値 & マージンms)** |
| **LLM感情絵文字** | なし | Gemini 2.5 Flash のみ | **Gemini API & Ollama (Local) 両対応**<br>**ワンタップ感情絵文字パレットUI** |
| **設定永続化** | なし (起動毎リセット) | なし | **`irodori_config.json` への自動保存・復元** |
| **フォルダ選択** | パス手動入力 | パス手動入力 | **Windows GUI フォルダ選択ダイアログ** |
| **UIデザイン** | Gradio標準テーマ | Gradio標準テーマ | **カード型枠組み・スレートヘッダー帯**<br>**ダークモード / ライトモード完全両対応** |

---

## 本家 (Aratako/Irodori-TTS) の最新動向と関連プロジェクト

Web公式情報（[Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)）の最新データです。
- **本家最新コードベース**: v4-Small（BaseとVoiceDesignが統合された 3-branch conditioning モデル）。過去の v1, v2, v3 チェックポイントとも後方互換。
- **APIサーバー版**: OpenAI互換APIを提供する公式サーバーリポジトリ [Irodori-TTS-Server](https://github.com/Aratako/Irodori-TTS-Server) が公開されています。

---

## 動作環境 (System Requirements)
- **OS**: Windows 10/11 (または Linux)
- **GPU**: NVIDIA GeForce GPU (CUDA 12.8 推奨)
- **Python**: 3.10 〜 3.12 (`uv` または標準 `pip` 環境)

---

## 他環境・他人のPCでの動作について

本WebUIは、配布先・他人のPCでも問題なく動作するように設計されています。

1. **Gemini API を使う場合**:
   使う人自身が [Google AI Studio](https://aistudio.google.com/) で無料の自分用 API キーを発行し、`irodori_config.json` に設定することで動作します。
2. **Ollama (ローカルLLM) を使う場合**:
   使う人のPCに Ollama をインストールすれば、外部APIなしで完全に独立動作します。相手のPCのGPUスペックに合わせて、ドロップダウンから好きなローカルモデルを選択可能です。
3. **LLMを使わない場合**:
   Gemini や Ollama がなくても、**Irodori-TTS（音声合成そのもの）は100%完全動作します。** WebUI上の感情絵文字パレットボタン（ワンタップ挿入）を使えば、手動で感情をコントロール可能です。

---

## 事前準備 (Prerequisites)

### 1. モデル重みについて
初回起動時に HuggingFace (`Aratako/Irodori-TTS-500M-v3` 等) から自動取得されます。

### 2. 参照音声 (Reference Audio) の用意
声質複製用の clean な `.wav` または `.mp3` 音声ファイルをご用意ください。

### 3. 感情制御LLMの事前準備 (選択式)
- **パターンA: Gemini API を使用する場合 (推奨・軽量)**
  `irodori_config.json` の `"gemini_api_key"` にご自身の API キーを設定してください。
- **パターンB: Ollama (ローカルLLM) を使用する場合**
  1. [Ollama公式サイト](https://ollama.com/) より Ollama をインストールし、起動しておきます。
  2. 使用したいモデルをダウンロードします:
     ```bash
     ollama pull hf.co/mradermacher/gemma-4-31B-it-abliterated-GGUF:Q4_K_M
     ```
  3. WebUIのラジオボタンで `Ollama (Local)` を選択すると、ローカルモデル一覧が自動取得されます。

---

## セットアップ手順

1. **設定ファイルの準備**:
   `irodori_config.json.example` をコピーして `irodori_config.json` を作成し、必要に応じて編集します。
   ```bash
   copy irodori_config.json.example irodori_config.json
   ```
2. **依存ライブラリのインストール**:
   ```bash
   uv sync --extra cu128
   ```

---

## 使い方ガイド (Usage)

1. `run_irodori_webui_enhance.bat` をダブルクリックして起動します。
2. ブラウザで `http://127.0.0.1:7860` を開きます。
3. **推奨パラメータ設定値ガイド**:
   - **トリム閾値**: `0.001` (ノイズ部分のみをカット)
   - **トリムマージン**: `20 ms` (発音の頭切れを防止する安全余白)
   - **語尾フェードアウト**: `0.25 秒` (語尾のブツ切り感を消し柔らかく減衰)
4. テキストボックスに文章を入力し、`Generate` ボタンをクリックします。

---

## トラブルシューティング & FAQ

- **Q. 音声の語尾が途切れる / ブツ切りノイズが入る**
  → 語尾フェードアウトをONにし、トリムマージンを 20ms 以上に設定してください。
- **Q. 絵文字自動付与ボタンが動かない**
  → Gemini APIキーの設定、または Ollama サービスの起動状態を確認してください。
- **Q. 出力フォルダを変更したい**
  → 「フォルダ選択」ボタンをクリックし、ダイアログから任意の保存先フォルダを指定できます。

---

## 謝辞・クレジット (Acknowledgments & Credits)

本拡張プロジェクトは、以下の素晴らしいオープンソースプロジェクトおよび開発者の皆様の成果に基づき作成されています。深謝申しあげます。

- **[Irodori-TTS (Aratako 氏)](https://github.com/Aratako/Irodori-TTS)**:
  高品質な Flow Matching 日本語音声合成モデルおよび基盤WebUIを開発・公開していただいた Aratako 氏に深く感謝いたします。
- **第一世代エンハンス版 開発コミュニティの皆様**:
  複数行テキストの一括生成機能やAI絵文字自動挿入という画期的なアイディアとベーススクリプトを提供していただいた有志開発者の皆様に心より感謝いたします。
