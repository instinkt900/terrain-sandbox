//! Load WGSL from disk, check it with naga, and watch the folder for changes.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};

use notify::{RecursiveMode, Watcher};

/// The shader folder in the source tree. Shaders load from here at run time,
/// so you can edit them while the program runs.
pub fn shader_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders")
}

/// Read a shader and check it. The error string is ready to show to a person.
pub fn load_wgsl(name: &str) -> Result<String, String> {
    let path = shader_dir().join(name);
    let source = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    validate_wgsl(name, &source)?;
    Ok(source)
}

/// Parse and validate WGSL with naga (the shader compiler inside wgpu).
/// Doing this ourselves means a typo gives an error message, not a crash.
pub fn validate_wgsl(name: &str, source: &str) -> Result<(), String> {
    use wgpu::naga;
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|e| e.emit_to_string_with_path(source, name))?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    )
    .validate(&module)
    .map_err(|e| e.emit_to_string_with_path(source, name))?;
    Ok(())
}

/// Make a shader module from source that `load_wgsl` has already checked.
pub fn create_module(device: &wgpu::Device, name: &str, source: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(name),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    })
}

/// Tells us which shader files changed since the last call.
pub struct ShaderWatcher {
    // Keep the watcher alive: dropping it stops the watch.
    _watcher: notify::RecommendedWatcher,
    events: Receiver<notify::Result<notify::Event>>,
}

impl ShaderWatcher {
    pub fn new() -> notify::Result<Self> {
        let (sender, events) = mpsc::channel();
        let mut watcher = notify::recommended_watcher(sender)?;
        watcher.watch(&shader_dir(), RecursiveMode::NonRecursive)?;
        Ok(Self {
            _watcher: watcher,
            events,
        })
    }

    /// File names (e.g. "terrain.wgsl") changed since the last call. Does not block.
    pub fn changed(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .events
            .try_iter()
            .filter_map(Result::ok)
            .filter(|event| event.kind.is_modify() || event.kind.is_create())
            .flat_map(|event| event.paths)
            .filter_map(|path| path.file_name()?.to_str().map(str::to_owned))
            .filter(|name| name.ends_with(".wgsl"))
            .collect();
        names.sort();
        names.dedup(); // one save can give several events
        names
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every shader in src/shaders must parse and validate.
    #[test]
    fn all_shaders_validate() {
        let mut count = 0;
        for entry in std::fs::read_dir(shader_dir()).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "wgsl") {
                let name = path.file_name().unwrap().to_str().unwrap();
                if let Err(e) = load_wgsl(name) {
                    panic!("{e}");
                }
                count += 1;
            }
        }
        assert!(count > 0, "no shaders found");
    }

    #[test]
    fn a_broken_shader_gives_a_readable_error() {
        let err = validate_wgsl("broken.wgsl", "fn main() -> f32 { return 1.0 + ; }").unwrap_err();
        assert!(err.contains("broken.wgsl"), "{err}");
    }
}
