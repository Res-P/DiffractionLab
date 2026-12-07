fn main() {
    println!("cargo:rerun-if-changed=resources/icon.png");

    #[cfg(windows)]
    {
        use std::env;
        use std::path::Path;
        use image::imageops::FilterType;

        let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
        let ico_path = Path::new(&out_dir).join("icon.ico");

        let img = image::open("resources/icon.png").expect("Failed to open resources/icon.png");
        let (w, h) = (img.width(), img.height());
        let resized = if w > 256 || h > 256 {
            img.resize_exact(256, 256, FilterType::Lanczos3)
        } else {
            img
        };
        resized
            .save_with_format(&ico_path, image::ImageFormat::Ico)
            .expect("Failed to save icon.ico");

        let mut res = winresource::WindowsResource::new();
        res.set_icon(ico_path.to_str().expect("Invalid ico path"));
        res.compile().expect("Failed to compile Windows icon resource");
    }
}
