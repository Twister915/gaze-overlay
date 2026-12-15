//! Embeds an application manifest that asks for common controls v6, so the settings window's
//! controls get the current visual styles. Done with linker arguments only (MSVC `link.exe`
//! generates and embeds the manifest), no resource compiler.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let target = std::env::var("TARGET").unwrap_or_default();
    if !target.contains("windows-msvc") {
        return;
    }
    // Every linked target (the program, and the test executables, so the settings window's
    // snapshot test renders the controls as the program does).
    println!("cargo:rustc-link-arg=/MANIFEST:EMBED");
    println!(
        "cargo:rustc-link-arg=/MANIFESTDEPENDENCY:type='win32' name='Microsoft.Windows.Common-Controls' version='6.0.0.0' \
         processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'"
    );
}
