fn main() {
    println!("cargo:rerun-if-changed=assets/icon.ico");
    println!("cargo:rerun-if-changed=assets/icon_64.rgba");
    #[cfg(windows)]
    {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon.ico");
        res.set("ProductName", "VaporFit");
        res.set("FileDescription", "VaporFit — FTIR Atmospheric Vapor Correction");
        if let Err(e) = res.compile() {
            println!("cargo:warning=Could not embed Windows icon: {e}");
        }
    }
}
