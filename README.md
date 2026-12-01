# tensorflow-rust-example

本リポジトリは、書籍で紹介した TensorFlow を Rust から利用するサンプルコードの保存用です。

## 保守終了について

本リポジトリの保守は終了しました。今後の機能追加、依存関係の更新、セキュリティ修正は行わず、書籍の内容を参照するためにコードを公開しています。リポジトリはアーカイブする予定です。

利用している [TensorFlow Rust バインディング](https://github.com/tensorflow/rust) は、2026年3月17日にアーカイブされました。本リポジトリにも、同バインディングが依存する `protobuf`・`zip` などに既知の脆弱性が残っています。アーカイブによって、これらの脆弱性が修正されるわけではありません。

学習・参照用としてご利用ください。新規開発や本番環境での利用は推奨しません。また、サンプルの実行に際して、信頼できないモデルや入力ファイルを読み込ませないでください。

既知の問題については、[依存更新PRの残件](https://github.com/emergent/tensorflow-rust-examples/pull/3) と [Dependabot の警告](https://github.com/emergent/tensorflow-rust-examples/security/dependabot) を参照してください。

## サンプル

- [Fashion MNIST](./fashion_mnist)
- [Object Detection](./object_detection/)

## 最後に確認した環境と検証範囲

2026年12月1日に、以下の環境で [GitHub Actions のCIが成功](https://github.com/emergent/tensorflow-rust-examples/actions/runs/46592011895) したことを確認しています。

- OS: Ubuntu 24.04（x86_64）
- Rust: 実行時点の stable ツールチェーン
- TensorFlow C ライブラリ: 2.13.0（CPU版）
- Rust の依存関係: リポジトリの `Cargo.lock` に固定したバージョン

確認したコマンドは以下のとおりです。

```sh
cargo fmt --all -- --check
cargo check --workspace --all-targets --locked
cargo test --workspace --locked
```

CIで確認したのはフォーマット、コンパイル、既存の単体テストです。モデルを使った実際の推論や CUDA/GPU 実行は検証していません。CIの成功は、既知の脆弱性の解消や、今後の環境での動作を保証するものではありません。
