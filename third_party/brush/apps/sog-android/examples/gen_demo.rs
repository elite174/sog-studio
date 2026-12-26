use std::path::PathBuf;

fn main() {
    let out = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("demo_check.sog"));
    let report = sog_engine::demo::generate_demo_sog(&out).expect("Failed to generate demo SOG");
    println!(
        "Generated {} ({} splats, {}x{}, {} bytes)",
        out.display(),
        report.splat_count,
        report.width,
        report.height,
        report.file_size_bytes
    );
}
