# tensorflow-rust-example

- [Fashion MNIST](./fashion_mnist)
- [Object Detection](./object_detection/)

## CI

GitHub Actions runs formatting checks, `cargo check --workspace --all-targets --locked`,
and `cargo test --workspace --locked` on pull requests and pushes to `main`.
The workflow uses stable Rust and the TensorFlow 2.13.0 CPU C library on Linux.
It does not run model inference or validate CUDA/GPU execution.
