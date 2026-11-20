# Irodori-TTS Speaker Inversion Studio (for Enhanced Plus v0.4.1)

[![Target Model](https://img.shields.io/badge/Target%20Model-v4.1--Small%20%2F%20v4--Small%20(RF)-blue)](configs/train_v4_small_speaker_inversion.yaml)
[![WebUI Port](https://img.shields.io/badge/Standalone%20Port-7861-success)](run_speaker_inversion_webui.bat)
[![ASR](https://img.shields.io/badge/Transcript-litagin%2Fanime--whisper-orange)](https://huggingface.co/litagin/anime-whisper)
[![Main README](https://img.shields.io/badge/Back%20to-README.md-181717)](README.md)

> **📌 ガイドの位置づけ**: 本ドキュメントは、[Irodori-TTS Enhanced Plus](README.md) に同梱された話者埋め込み（`*.speaker.safetensors`）作成専用の独立 WebUI **「Speaker Inversion Studio」** の開発背景・導入仕様・実践操作ガイドです。  
> 本番推論 WebUI（`run_irodori_enhanced_plus_webui.bat` / ポート **`7860`**）とは完全に分離されており、ポート **`7861`** で共存します。

---

## 1. なぜこの専用 GUI を開発したのか（開発背景と解決する課題）

Irodori-TTS の Speaker Inversion（話者参照音声なしで特定の声質・話し方を再現する軽量埋め込み学習）は強力ですが、公式の CLI ツール群のまま実運用しようとすると、特に Windows ローカル環境では以下の **5 つの現実的な障壁** に突き当たります。

1. **前処理の手間と作業データの分散**  
   クリップごとのテキスト用意、`source.jsonl` の手組み、`DACVAECodec`（32次元 Latent）への事前変換コマンド、学習、チェックポイント確認を別々のスクリプトや手作業で行う必要があり、複数話者を並行管理しづらい問題がありました。
2. **Windows 環境での `torchcodec` / FFmpeg 依存エラー**  
   Static 版 FFmpeg を利用する環境等において、汎用音声読み込みパイプラインが内部で `torchcodec`（Shared DLL 前提）を要求して失敗するケースがあり、`.mp3` や `.mp4` を投入するだけで処理が停止してしまう課題がありました。
3. **非言語発声・感情・息遣いを含む日本語文字起こしの修正環境不足**  
   掛け声や息遣いも声質学習に重要ですが、学習テキストにズレや空白・記号のみ行があると質が落ちたり `normalize_text()` 後に空文字エラーを起こします。音声を聞きながら表と修正欄で即座に手直しできる環境が必要でした。
4. **少サンプル学習終盤の「過学習・早口化」を見抜いて良ステップを残せない問題**  
   10 本前後の少サンプルに対して 3000 step まで学習を進めると、終盤（`checkpoint_final`）で話速予測（Duration）が過剰に短くなり**早口・滑舌劣化**が起きるケースがあります。途中の良好なステップ（例: `checkpoint_0001000`）を固定シード・抑揚文で聴き比べ、わかりやすい名前（話者名・日付・ステップ付き）で保管できる仕組みが不可欠でした。
5. **本番推論 WebUI（ポート `7860`）との VRAM 競合・設定混線**  
   学習・文字起こしは VRAM 消費が大きいため、推論 WebUI とプロセスや設定ファイルを分離しつつ、Step 1（文字起こし）と Step 2（Latent エンコード）を一時サブプロセス（`speaker_inversion_worker.py`）で実行して完了時に自動終了させることで VRAM・システムメモリを完全解放する独立スタジオ型 UI として設計しました。

### 公式 CLI 手順との機能比較表

| 比較項目 | ① 従来の公式 CLI 手順 | ② Speaker Inversion Studio（ポート `7861`） |
|---|---|---|
| **作業手順** | マニフェスト作成・変換・学習・推論を各 CLI で手動連結 | **Step 1〜4 の単一 WebUI で一気通貫操作（Step 1/2 は完了時サブプロセス完全解放）** |
| **音声・動画入力** | 手動で WAV 整形が必要 | **`.wav/.flac/.ogg` は FFmpeg なし直読 / `.mp3/.m4a/.mp4` 等は FFmpeg 自動 WAV 変換** |
| **文字起こし・編集** | 別途外部ツールで文字起こし ＆ JSONL 手作成 | **`litagin/anime-whisper` 内蔵 ＋ クリップ試聴＆テーブル/修正欄で即保存** |
| **学習進捗・安全停止** | ターミナルログ目視のみ・中断時プロセス残存注意 | **CMD 進捗表示 ＋ 250 step 区間 ETA 予測 ＋ 誤操作ロック ＋ プロセスツリー安全停止** |
| **設定保持・復元** | 毎回コマンド引数を指定 | **`speaker_inversion_config.json` で前回実行値を自動復元・確認付きリセット・試聴カスタム5枠保存（標準4種保護）** |
| **最良ステップ選別・保管** | `checkpoint_final` 等を手動リネーム・管理 | **表クリック＆同一 Seed 抑揚プリセットで途中世代を比較試聴 → `models/speakers/` へ変数付き固有名エクスポート** |

---

## 2. 起動方法・環境要件・ドライブ非依存仕様

### 2.1 起動方法
* **Windows（推奨）**: リポジトリ直下の [run_speaker_inversion_webui.bat](run_speaker_inversion_webui.bat) をダブルクリックします（`.venv\Scripts\python.exe` を優先使用し、未存在時は `uv run --no-sync python` にフォールバック）。
* **コマンドライン**:
  ```bash
  .venv\Scripts\python.exe gradio_app_speaker_inversion.py --server-port 7861
  ```
* 起動後、ブラウザが自動で `http://127.0.0.1:7861` を開きます（本番推論 WebUI `http://127.0.0.1:7860` とは別プロセスで共存）。

### 2.2 Git 配布互換 ＆ キャッシュ相対固定
* **追加 Python パッケージ不要**: 既存の `Irodori-TTS` 仮想環境（`.venv`）のみで動作し、`requirements.txt` や `pyproject.toml` の改変は不要です。
* **Cドライブ非依存・相対パス管理**: 起動バッチおよびコード先頭で `HF_HOME` / `HF_DATASETS_CACHE` / `TORCH_HOME` / `TEMP` / `TMP` / `GRADIO_TEMP_DIR` をリポジトリ直下（`hf_cache/`・`.tmp/`）へ固定します。

### 2.3 初回実行時の自動ダウンロード仕様（`hf_cache/`）
別の PC へ Git クローンして初めて各ステップを実行する際は、必要に応じて以下のモデルが Hugging Face Hub から自動取得されます（取得後はキャッシュまたはローカル配置ファイルからオフライン動作可能）。初回にすべて新規取得する場合は **合計数 GB 規模の空き容量** とネットワーク接続が必要です。

| 使用ステップ | 役割 | モデル / リポジトリ ID | 備考 |
|---|---|---|---|
| Step 1 | 音声文字起こし | `litagin/anime-whisper` | 掛け声・息遣い・非言語発声対応。推論完了後 VRAM から即解放 |
| Step 2 | 32次元 Latent エンコード | `Aratako/Semantic-DACVAE-Japanese-32dim` | `DACVAECodec` で `.pt` 特徴量を生成 |
| Step 3 / 4 | 学習ベースモデル ＆ 試聴 | `Aratako/Irodori-TTS-v4.1-Small` | `models/` 配下にローカル `.safetensors` / `.pt` がある場合は自動検出し優先使用 |
| Step 3 | テキストトークナイザ | `sbintuitions/modernbert-ja-310m` | `train.py` 初回学習時に設定・トークナイザとして自動取得 |

### 2.4 音声・動画フォーマット 2 段対応仕様

| 対応区分 | 対象拡張子 | 処理経路と必要環境 |
|---|---|---|
| ✅ **FFmpeg なし直接処理**（`soundfile` 直読） | `.wav`, `.flac`, `.ogg` | FFmpeg 未導入の PC でも追加ツール不要でそのまま取込・前処理が可能 |
| 🔄 **FFmpeg 自動変換パス** | `.mp3`, `.m4a`, `.aac`, `.opus`, `.wma`, `.aiff`, `.aif`, `.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v` | システム `PATH` または Windows WinGet パッケージ配下の `ffmpeg.exe` を自動検出し、作業フォルダ（`data/speaker_inversion/<話者名>/audio/`）へモノラル PCM WAV 展開。未導入環境では破損させず導入案内（`winget install Gyan.FFmpeg` 等）を表示してスキップ |

---

## 3. 失敗しない実践ワークフロー（使い方ガイド）

### Step 0: プロジェクト設定 ＆ 環境確認（共通ヘッダー）
1. WebUI 最上部の **「話者プロジェクト名」** に作成したい話者名（日本語・半角英数どちらも可。OS 禁止文字は自動サニタイズ）を入力し、**「📁 プロジェクト読込 / 新規作成」** をクリックします。
   * 学習データは `data/speaker_inversion/<話者名>/`、中間チェックポイントは `outputs/speaker_inversion/<話者名>/` にプロジェクト単位で整理されます。
2. すぐ下の **環境ステータス表示** で、GPU / VRAM / `bf16` 対応状況・FFmpeg 検出・`audiotools` 有無・ベースモデルと主要モデルのキャッシュ状態をひと目で確認できます。

---

### Step 1: 素材の準備・投入・文字起こし（`anime-whisper`）＆ 微修正
#### 良質な話者埋め込みを作る素材のコツ
* **1 クリップの長さ**: **3〜15 秒程度**（5〜10 秒前後の自然な発話文が扱いやすく、1 秒未満は短すぎ警告、30 秒超は学習時に切り詰められるため長尺警告が出ます）。
* **サンプル数・合計時間**:
  * 数本〜10 本前後からでも学習自体は可能ですが、声色・抑揚を安定させる実用目安は **BGM・リバーブ・他者声の混入がないクリーン音声を 10〜30 本以上（合計約 1〜5 分以上）** です（本数を増やすこと以上に、ノイズ除去と文字起こし精度が品質に直結します）。

#### 操作手順
1. 音声・動画ファイルを画面上部へ **ドラッグ＆ドロップ** するか、右側 **「ローカルフォルダ一括読込パス」**（📂 フォルダ選択ダイアログ対応）から **「📥 フォルダ読込」** を実行します。
2. **「🎙️ 未入力行のみ文字起こし (`anime-whisper`)」** を押します。処理は一時サブプロセス（`speaker_inversion_worker.py`）で実行され、進捗は WebUI 進捗バーと起動時 CMD コンソール双方へリアルタイム出力されます。完了と同時に子プロセスごと終了して VRAM・システムメモリを完全解放します（再実行時は数秒の再起動・モデル読込コストがかかります）。
3. テーブルの行をクリックすると下の音声プレイヤーに読み込まれます。音声を聴きながら、誤認識・句読点・掛け声や息遣いをテーブルセル直接編集または **「↩️ 修正テキストを表へ反映＆保存」** で微修正します。不要なクリップは左端 **「採用」チェックボックス** を外して学習から除外できます。
4. プロジェクト内の素材を入れ直したい場合は **「🗑️ 一覧＆作業データをクリア」** を使用します。確認ダイアログ承認後に、テーブル一覧に加えてプロジェクト内へコピー済みの音声ファイル（`audio/`）および Step 2 前処理データ（`source.jsonl`・`latents/*.pt`・`target_speaker_manifest.jsonl`）を一括削除し、旧ファイルの残存（`_1.wav` 重複）や Step 2 押し忘れによる旧マニフェスト誤学習を防ぎます（※元フォルダの原本ファイルおよび `outputs/` の学習済み成果物は削除されません）。

---

### Step 2: `source.jsonl` 作成 ＆ DACVAE Latent 前処理
1. **「ラウドネス正規化 (`-16.0 dB` / `audiotools` 使用)」** を確認します（`descript-audiotools` 導入環境では既定 ON。未導入環境へ持って行った場合は自動で OFF にフォールバックします）。
2. **「⚙️ `source.jsonl` 生成 ＆ DACVAE Latent 作成」** を実行します。
   * **事前ガード**: `normalize_text()` 正規化後に空文字になってしまう行（例: `【】` など括弧除去後に文字が残らない行）がある場合はエラー防止のため前処理を中止して対象ファイル名を案内します。
   * Latent エンコードも一時サブプロセス（`speaker_inversion_worker.py`）で実行され、完了と同時に VRAM・システムメモリを完全解放した状態で Step 3 学習へ進めます（再実行時は数秒の再読込コストがかかります）。
   * 正常終了すると `data/speaker_inversion/<話者名>/` に `source.jsonl`、`latents/*.pt`、`target_speaker_manifest.jsonl` が生成されます。

---

### Step 3: Speaker Inversion 学習実行（`train.py`）

> **⚠️ モデル互換性の重要な制約**:  
> 本 WebUI の学習設定 [configs/train_v4_small_speaker_inversion.yaml](configs/train_v4_small_speaker_inversion.yaml) は **`Irodori-TTS v4.1-Small` / `v4-Small`（RF 学習モデル）専用** です。  
> **`v4-Large` 系モデルとは隠れ次元やモデル構造が異なるため互換性がありません。ベースモデルには指定しないでください**（※開発環境では `v4-Large` 指定時の実機テストは未実施です）。

1. **ベースモデル**: `models/v4.1-Small/model.safetensors` 等のローカル配置モデル、または `Aratako/Irodori-TTS-v4.1-Small` が選ばれていることを確認します（カスタムパスや既定 HF Repo 指定も可。継続学習時は「継続学習用 初期 `.speaker.safetensors`」を指定可能）。
2. **主要パラメーター目安**:
   * `max_steps=3000`, `save_every=250`, `learning_rate=0.01`, `speaker_inversion_tokens=16`, `num_workers=0`（Windows でのマルチプロセス遅延・ゾンビ化防止のため `0` 推奨）が初期設定です。
   * `checkpoint_best_n: 0` 設定により、全 `save_every` ステップの中間チェックポイントが削除されず残ります。

#### Windows ＆ GPU VRAM 別パラメーター目安（24GB / 16GB / 8GB）
※ 学習開始前にポート `7860` 等の他推論モデルが VRAM を占有していない前提、かつ設定 YAML の `gradient_checkpointing: true` 有効時の目安です（`v4.1-Small` はベース重みの `fp32` 保持だけで約 3.1GB を消費し、活性メモリや参照 Latent が加算されます）。

| GPU VRAM | `batch_size` | `gradient_accumulation_steps` | `precision` | 実測状況・注意事項 |
|---|---|---|---|---|
| **24GB 以上**（RTX 4090 / 3090 等） | **`8` 〜 `16`**（長尺中心時は `4〜8`） | **`1` 〜 `2`**（`batch_size=16` 時 `1`） | `bf16` | **実測済み（RTX 4090 24GB で E2E 動作検証済）**。公式 YAML の実効バッチ `16` に寄せても余裕があり高速。UI 既定 `4 × 2` は低 VRAM 向け安全初期値です。 |
| **16GB クラス**（RTX 4060 Ti 16GB / 4080 等） | **`2` 〜 `4`** | **`2` 〜 `4`** | `bf16` | **※実機未計測（参考目安）**。`batch_size=16` では OOM リスクが高いためバッチを下げ勾配累積で補います。各クリップは 15 秒以内推奨。 |
| **8GB クラス**（RTX 3060 8GB / 4060 8GB 等） | **`1`**（上限 `1`） | **`8` 〜 `16`** | `bf16` | **※非推奨・動作未保証（OOM リスク高）**。重み保持約 3.1GB＋CUDA 作業領域＋活性メモリにより、クリップ長次第では `batch_size=1` でも CUDA Out of Memory となる可能性が高いです。試す場合は短尺（10 秒未満）中心に絞ってください。 |

3. **「🚀 学習開始 (`train.py`)」** をクリックすると、他ボタン・入力欄は誤操作防止のため安全ロックされ、2 秒おきに学習ログと **250 step 区間基準の残り推定時間（ETA）** が自動更新されます（ページ再読込時はサーバー側の実行状態を再取得して同期する設計ですが、学習実行中の途中再読込は実機未検証です）。途中で止めたい場合は **「⏹️ 安全停止（プロセスツリー終了）」** を使用してください。

---

### Step 4: 中間世代の比較試聴 ＆ 固有名エクスポート（`models/speakers/`）

#### 💡 過学習（早口化）を見抜いて最良ステップを選ぶコツ
10 本前後の少サンプルに対して `lr=0.01`（スケジューラなし / `duration_backprop_to_condition: false`）で 3000 step まで学習すると、後半にかけて埋め込み分布が偏って Duration（発話時間）予測が短くなり、**`checkpoint_final` に向かうほど不自然な早口・滑舌低下が起きる** ことがあります。
1. Step 4 のチェックポイント一覧表の行（例: `checkpoint_0001000.speaker.safetensors` や `checkpoint_final.speaker.safetensors` など）をクリックして試聴対象を切り替えます。
2. **「📝 試聴テキストプリセット（標準4種＋カスタム5枠）」**（例: `抑揚・感情比較（驚き〜疑問〜笑顔・推奨）`）を選び、**`Seed` を固定（例: `42`）** した状態で複数ステップを **「🔊 簡易試聴テスト実行」** で聴き比べ、声色の似方と自然な話速・抑揚のバランスが最も良い世代を特定します。
   * **カスタム枠（`カスタム 1（自由保存）`〜`カスタム 5（自由保存）`）の保存**: 試聴テキスト欄に任意の文を入力してカスタム枠を選び、**「💾 選択中カスタム枠へ保存」** をクリックすると `speaker_inversion_config.json` に永続保存されます（未保存の空カスタム枠に切り替えた際は、現在入力中のテキストを消さずに保持します）。
   * **標準 4 プリセットの保護**: 既存の標準 4 種を選択中は保存ボタンが無効化され、バックエンド側でも標準 4 枠への上書きは禁止されています。また「初期値に戻す」を実行してもカスタム枠の保存内容は保護されます。

#### 💾 選択チェックポイントを固有名で保存（`models/speakers/` 固定ベース）
親学習コード（`train.py`）のファイル生成仕様を変更することなく、採用を決めたチェックポイントだけを整理された名前で保管・検証コピーできます。
* **保存先ベース（固定）**: `models/speakers/`（Git 除外対象かつ本 UI のベースモデル自動検索からは `.speaker.safetensors` として除外されるため競合しません）
* **既定プリフィックスパターン**: `%date%/%話者名%_%step%`
  * 例: `models/speakers/2026-11-17/default_speaker_0001000.speaker.safetensors`
* **利用可能な変数一覧**:

| 変数名（全角 `％...％` も許容） | 展開される値 | 例 |
|---|---|---|
| `%話者名%` / `%speaker%` / `%project%` | サニタイズ済み話者プロジェクト名 | `my_character` |
| `%date%` | 実行日の日付（`YYYY-MM-DD`） | `2026-11-17` |
| `%time%` | 実行時刻（`HHMMSS`） | `192030` |
| `%step%` | ステップ表記（数値または `final`） | `0001000` / `final` |
| `%ckpt%` | 元チェックポイントのベース名 | `checkpoint_0001000` |

* 拡張子 `.speaker.safetensors` は自動付与され、`..` やドライブレター・UNC パスなど `models/speakers/` 外への不正パスはセキュリティ上ブロックされます。
* **「💾 選択チェックポイントを固有名で保存」** を押すと、`load_speaker_inversion_payload()` でテンソルを検証したうえで元精度 (`dtype`) を保って保存・再検証し、画面上部の **「貼付用フルパス」欄へ保存先フルパスを自動反映** します。

#### 本番推論 WebUI（ポート `7860`）での使用方法
1. 簡易試聴を行った直後で本番 WebUI を動かす場合は、先に **「🧹 試聴モデル VRAM 解放」** を押して VRAM を空けておきます。
2. Step 4 上部の **貼付用フルパス** をコピーします（未エクスポートの中間チェックポイント直パスでも、`models/speakers/` へ固有名保存したパスでもそのまま使えます）。
3. [run_irodori_enhanced_plus_webui.bat](run_irodori_enhanced_plus_webui.bat)（ポート `7860`）を開き、**「🧬 Speaker Embedding」タブ** へ貼り付けて音声生成をお楽しみください（感情絵文字パレットや複数行テキスト・語尾コサインフェードアウトとそのまま併用できます）。

---

## 4. 設定の永続化とリセット仕様（`speaker_inversion_config.json`）

* **設定 JSON 構造**: リポジトリ直下に `speaker_inversion_config.json`（`.gitignore` 指定済み）を自動生成し、IrodoriTTS 本体の `irodori_config.json` と同じ **`defaults`（標準初期値）** と **`saved`（前回実行時設定）** の 2 系統に加えて、**`custom_preview_presets`（試聴用カスタム枠 1〜5）** を保持します。
* **自動保存されるタイミング**: プロジェクト読込/作成・ドロップ取込・フォルダ読込・文字起こし・Step 2 前処理・Step 3 学習開始・Step 4 試聴実行・Step 4 固有名保存の実行時に関連入力を保存します（カスタム枠自体は「💾 選択中カスタム枠へ保存」ボタンで明示保存）。
* **起動 / F5 リロード時の安全復元**: GPU 構成変更（`bf16` 非対応環境への移行）・`audiotools` 未導入・移動済みローカルモデル欠損などがあった場合はエラーにせず安全な `defaults` へ自動フォールバックします。
* **初期値に戻すボタン（確認ダイアログ付き / 学習実行中は無効化）**:
  * **共通ヘッダー「🔄 全設定を初期値に戻す」**: 全項目および `saved` を `defaults` に初期化し、プロジェクト表示を `default_speaker` に再同期（※登録済み `custom_preview_presets` の 5 枠は保護され消去されません）
  * **Step 3「🔄 学習設定を初期値に戻す」**: Step 3 学習パラメーターのみ初期化
  * **Step 4「🔄 試聴・保存設定を初期値に戻す」**: Step 4 試聴設定・固有名保存パターンのみ初期化（※`custom_preview_presets` は保護されます）

---

## 5. 既知の制約・エラー仕様と確認範囲

※ 実機テスト済みの項目と、コード上の設計仕様（条件により実機未検証）を区別して記載します。

| 項目 | 確認状況 | 仕様・原因と対処方法 |
|---|---|---|
| **終盤（`final`）に向かって早口になる** | **実利用で確認済み** | 10 本前後の少サンプルに対して 3000 step 学習した際、終盤にかけて過学習により早口化する事例を確認済みです。Step 4 の表から `checkpoint_0001000` や `checkpoint_final` 等の中間世代を同一 Seed・同一テキストで試聴比較し、自然な世代を採用してください。 |
| **Step 2 が空文字ガードで中止される** | **実装＋単体テスト確認済み** | 採用行に空欄や `normalize_text()` 適用後が空文字になる文字列（単体テストでは `【】` で検証済み）があると前処理を安全中止し対象ファイル名を案内します。テキストを修正するか「採用」チェックを外して再実行してください。 |
| **音声・動画ファイルが取り込まれない / スキップされる** | **設計仕様（一部未検証）** | 非対応拡張子（`.xyz` 等）のスキップは単体テスト確認済みです。コード仕様上は FFmpeg 未検出時や変換失敗・音声読込エラー時も破損ファイルを作らずエラー欄・ログに理由を出してスキップする実装です（※開発 PC には FFmpeg が導入済みのため、FFmpeg 未導入環境での実挙動は実測していません）。 |
| **`v4-Large` モデルとの非互換制約** | **設計仕様（未テスト）** | 本 UI の標準 YAML（`configs/train_v4_small_speaker_inversion.yaml`）は `v4.1-Small` / `v4-Small` 専用設計のため `v4-Large` 系とは互換性がありません（※`v4-Large` を指定した学習実行テストは未実施です）。 |
| **CUDA Out of Memory (OOM) について** | **実機未発生・未検証** | 本開発環境（RTX 4090 / 24GB VRAM）では学習中・前処理中の OOM は発生していないため、OOM 時の個別設定変更による回避効果は実測していません。低 VRAM 環境での参考設定・リスク注記は第 3 章の表をご参照ください。 |

---

## 6. モジュール構成・ライセンス

* **`run_speaker_inversion_webui.bat`**: ポート `7861` 起動バッチ（キャッシュ・一時フォルダ相対固定、`.venv` 優先 / `uv` フォールバック）
* **`gradio_app_speaker_inversion.py`**: Step 1〜4 UI、排他ロック・状態復元・確認ダイアログ付きリセット・カスタム試聴プリセット 5 枠（標準 4 種保護）・固有名保存トリガー
* **`speaker_inversion_pipeline.py`**: FFmpeg 検出＆WAV 変換、音声検証、一時ワーカーサブプロセス呼び出し（`speaker_inversion_worker.py`）、`train.py` サブプロセス＋ETA 計測、簡易試聴、`speaker_inversion_config.json` 設定/カスタム枠管理、`models/speakers/` エクスポート
* **`speaker_inversion_worker.py`**: Step 1（文字起こし）および Step 2（`DACVAECodec` Latent エンコード）を実行し、完了と同時にプロセス終了で VRAM・システムメモリを完全解放する専用サブプロセスワーカー
* **`speaker_inversion_transcriber.py`**: `litagin/anime-whisper` 直接推論（30 秒チャンク自動分割・VRAM 解放・CMD ログ）
* **`configs/train_v4_small_speaker_inversion.yaml`**: `v4.1-Small` / `v4-Small` 専用 Speaker Inversion 学習設定
* **ライセンス・倫理規定**: MIT License および [README.md](README.md) の利用規約・倫理規定（無断の音声クローン禁止等）に準拠します。
