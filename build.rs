fn main() {
    #[cfg(windows)]
    {
        // Embed icon.ico as the exe's MAINICON resource so the taskbar,
        // Alt-Tab and Explorer always show it (without it Windows falls back
        // to a generic icon that can render blank/vanish, e.g. after the
        // auto-restart recreates the window).
        let mut res = winres::WindowsResource::new();
        res.set_icon("icon.ico");
        if let Err(e) = res.compile() {
            eprintln!("cargo:warning=winres icon embed failed: {e}");
        }
    }
}