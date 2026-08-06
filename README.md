# Irodori-TTS Enhance (fxty2006 拡張開発牁Ev0.1.0-enhance)

本リポジトリは、[Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)�E�本家�E�およ�E有志による褁E��行対応派生スクリプト�E�第一世代エンハンス版）をベ�Eスに、E��質ノイズ対策�ELLM感情絵斁E��アシスト�EUIチE��イン刷新を行っぁE[fxty2006 (CharanPoran)](https://github.com/fxty2006) による拡張開発牁E**`v0.1.0-enhance (Dev-Build)`** です、E

---

## 3つの系譜と機�E比輁E�� (3 Versions Comparison)

| 機�E・仕槁E| ① 本家 (Aratako/Irodori-TTS) | ② 第一世代エンハンス牁E| ③ 当�E魔改造牁E(fxty2006 `v0.1.0-enhance`) |
|---|---|---|---|
| **作老E/ 開発老E* | Aratako 氁E| 有志コミュニティ非�E式スクリプト | **fxty2006 (CharanPoran)** |
| **スクリプト吁E* | `gradio_app.py` | `gradio_app_enhance.py` (初期) | `gradio_app_enhance.py` (最新改修牁E |
| **対象モチE��** | v3/v4-Small (単一/統合モチE��) | v3モチE��中忁E| **v3 / v4-Small および互換モチE��** |
| **チE��スト�E劁E* | 1行単一チE��スチE| 褁E��行一括連続生戁E| 褁E��行一括連続生戁E|
| **音声結合 (Merge)** | なぁE| あり (基本結合) | **あり (前後�E行間無音秒数をミリ秒制御)** |
| **音質・ノイズ対筁E* | なぁE| なぁE| **語尾フェードアウチE(ブツ刁E��防止)**<br>**振幁E��リミング (閾値 & マ�Eジンms)** |
| **LLM感情絵斁E��E* | なぁE| Gemini 2.5 Flash のみ | **Gemini API & Ollama (Local) 両対忁E*<br>**ワンタチE�E感情絵斁E��パレチE��UI** |
| **設定永続化** | なぁE(起動毎リセチE��) | なぁE| **`irodori_config.json` への自動保存�E復允E* |
| **フォルダ選抁E* | パス手動入劁E| パス手動入劁E| **Windows GUI フォルダ選択ダイアログ** |
| **UIチE��イン** | Gradio標準テーチE| Gradio標準テーチE| **カード型枠絁E��・スレート�EチE��ー帯**<br>**ダークモーチE/ ライトモード完�E両対忁E* |

---

## 本家 (Aratako/Irodori-TTS) の最新動向と関連プロジェクチE

Web公式情報�E�EAratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)�E��E最新チE�Eタです、E
- **本家最新コード�Eース**: v4-Small�E�EaseとVoiceDesignが統合された 3-branch conditioning モチE���E�。過去の v1, v2, v3 チェチE��ポイントとも後方互換、E
- **APIサーバ�E牁E*: OpenAI互換APIを提供する�E式サーバ�Eリポジトリ [Irodori-TTS-Server](https://github.com/Aratako/Irodori-TTS-Server) が�E開されてぁE��す、E

---

## 動作環墁E(System Requirements)
- **OS**: Windows 10/11 (また�E Linux)
- **GPU**: NVIDIA GeForce GPU (CUDA 12.8 推奨)
- **Python**: 3.10 、E3.12 (`uv` また�E標溁E`pip` 環墁E

---

## 他環墁E�E他人のPCでの動作につぁE��

本WebUIは、E�E币E�E・他人のPCでも問題なく動作するよぁE��設計されてぁE��す、E

1. **Gemini API を使ぁE��吁E*:
   使ぁE��自身ぁE[Google AI Studio](https://aistudio.google.com/) で無料�E自刁E�� API キーを発行し、`irodori_config.json` に設定することで動作します、E
2. **Ollama (ローカルLLM) を使ぁE��吁E*:
   使ぁE��のPCに Ollama をインスト�Eルすれば、外部APIなしで完�Eに独立動作します。相手�EPCのGPUスペックに合わせて、ドロチE�Eダウンから好きなローカルモチE��を選択可能です、E
3. **LLMを使わなぁE��吁E*:
   Gemini めEOllama がなくても、E*Irodori-TTS�E�音声合�Eそ�Eも�E�E��E100%完�E動作します、E* WebUI上�E感情絵斁E��パレチE��ボタン�E�ワンタチE�E挿入�E�を使え�E、手動で感情をコントロール可能です、E

---

## 事前準備 (Prerequisites)

### 1. モチE��重みにつぁE��
初回起動時に HuggingFace (`Aratako/Irodori-TTS-500M-v3` 筁E から自動取得されます、E

### 2. 参�E音声 (Reference Audio) の用愁E
声質褁E��用の clean な `.wav` また�E `.mp3` 音声ファイルをご用意ください、E

### 3. 感情制御LLMの事前準備 (選択弁E
- **パターンA: Gemini API を使用する場吁E(推奨・軽釁E**
  `irodori_config.json` の `"gemini_api_key"` にご�E身の API キーを設定してください、E
- **パターンB: Ollama (ローカルLLM) を使用する場吁E*
  1. [Ollama公式サイチE(https://ollama.com/) より Ollama をインスト�Eルし、起動しておきます、E
  2. 使用したぁE��チE��をダウンロードしまぁE
     ```bash
     ollama pull hf.co/mradermacher/gemma-4-31B-it-abliterated-GGUF:Q4_K_M
     ```
  3. WebUIのラジオボタンで `Ollama (Local)` を選択すると、ローカルモチE��一覧が�E動取得されます、E

---

## セチE��アチE�E手頁E

1. **設定ファイルの準備**:
   `irodori_config.json.example` をコピ�Eして `irodori_config.json` を作�Eし、忁E��に応じて編雁E��ます、E
   ```bash
   copy irodori_config.json.example irodori_config.json
   ```
2. **依存ライブラリのインスト�Eル**:
   ```bash
   uv sync --extra cu128
   ```

---

## 使ぁE��ガイチE(Usage)

1. `run_irodori_webui_enhance.bat` をダブルクリチE��して起動します、E
2. ブラウザで `http://127.0.0.1:7860` を開きます、E
3. **推奨パラメータ設定値ガイチE*:
   - **トリム閾値**: `0.001` (ノイズ部刁E�EみをカチE��)
   - **トリムマ�Eジン**: `20 ms` (発音の頭刁E��を防止する安�E余白)
   - **語尾フェードアウチE*: `0.25 秒` (語尾のブツ刁E��感を消し柔らかく減衰)
4. チE��スト�EチE��スに斁E��を�E力し、`Generate` ボタンをクリチE��します、E

---

## トラブルシューチE��ング & FAQ

- **Q. 音声の語尾が途�Eれる / ブツ刁E��ノイズが�EめE*
  ↁE語尾フェードアウトをONにし、トリムマ�EジンめE20ms 以上に設定してください、E
- **Q. 絵斁E���E動付与�Eタンが動かなぁE*
  ↁEGemini APIキーの設定、また�E Ollama サービスの起動状態を確認してください、E
- **Q. 出力フォルダを変更したぁE*
  ↁE「フォルダ選択」�EタンをクリチE��し、ダイアログから任意�E保存�Eフォルダを指定できます、E

---

## 謝辞�EクレジチE�� (Acknowledgments & Credits)

本拡張プロジェクト�E、以下�E素晴らしぁE��ープンソースプロジェクトおよ�E開発老E�E皁E���E成果に基づき作�EされてぁE��す。深謝申しあげます、E

- **[Irodori-TTS (Aratako 氁E](https://github.com/Aratako/Irodori-TTS)**:
  高品質な Flow Matching 日本語音声合�EモチE��および基盤WebUIを開発・公開してぁE��だぁE�� Aratako 氏に深く感謝いたします、E
- **第一世代エンハンス牁E開発コミュニティの皁E��E*:
  褁E��行テキスト�E一括生�E機�EやAI絵斁E���E動挿入とぁE��画期的なアイチE��アとベ�Eススクリプトを提供してぁE��だぁE��有志開発老E�E皁E��に忁E��り感謝いたします、E
