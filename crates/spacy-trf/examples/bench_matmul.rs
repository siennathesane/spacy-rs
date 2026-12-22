//! Raw burn backend matmul benchmark — isolates kernel throughput from
//! pipeline overhead.
//! Run: cargo run -p spacy-trf --release --example bench_matmul
use burn::prelude::*;

fn bench(device: &burn::tensor::Device, label: &str) {
    // Encoder-shaped GEMMs: [n_tokens, 768] x [768, 768/3072]
    let m = 8192usize;
    let iters = 20;

    let a = Tensor::<2>::from_floats(burn::tensor::TensorData::new(vec![0.5f32; m * 768], [m, 768]), device);
    let b = Tensor::<2>::from_floats(burn::tensor::TensorData::new(vec![0.25f32; 768 * 768], [768, 768]), device);
    let warm = a.clone().matmul(b.clone()).into_data();
    device.sync().ok();
    let checksum: f32 = warm.as_slice().unwrap().iter().sum(); // sanity: nonzero
    println!("{label}: warmup checksum {checksum:.2}");
    let start = std::time::Instant::now();
    for _ in 0..iters {
        let out = a.clone().matmul(b.clone()).into_data();
        std::hint::black_box(out);
    }
    let sq_secs = start.elapsed().as_secs_f64() / iters as f64;
    let sq_gflops = 2.0 * (m * 768 * 768) as f64 / sq_secs / 1e9;
    println!("{label}: [8192,768]x[768,768] {sq_secs:.4}s/iter -> {sq_gflops:.1} GFLOPS");

    let c = Tensor::<2>::from_floats(burn::tensor::TensorData::new(vec![0.25f32; 768 * 3072], [768, 3072]), device);
    let start = std::time::Instant::now();
    for _ in 0..iters {
        let out = a.clone().matmul(c.clone()).into_data();
        std::hint::black_box(out);
    }
    let ffn_secs = start.elapsed().as_secs_f64() / iters as f64;
    let ffn_gflops = 2.0 * (m * 768 * 3072) as f64 / ffn_secs / 1e9;
    println!("{label}: [8192,768]x[768,3072] {ffn_secs:.4}s/iter -> {ffn_gflops:.1} GFLOPS");
}

fn main() {
    // burn 0.22's unified Device selects the backend per variant.
    let gpu = burn::tensor::Device::wgpu(Default::default());
    println!("wgpu device: {gpu:?}");
    bench(&gpu, "wgpu");

    let cpu = burn::tensor::Device::ndarray();
    bench(&cpu, "ndarray");
}
